# -*- coding: utf-8 -*-
"""
Input-Output Gravity Model (IOGM).

Extension of the SCGM using sector-level input-output information. For supplier sector p,
the probability that supplier i is linked to customer j (belonging to sector g_j) is

    p_ij = z * s_out_i * x_in_j / (1 + z * s_out_i * x_in_j),   x_in_j = s_in_j * s_{p,g_j} / s_{g_j}^in

where s_out_i is computed on the links of sector p, s_in_j is the total in-strength of j,
s_{p,g} is the flow from sector p to sector g and s_g^in the total inflow of sector g.
The candidate customers of sector p are all firms in sectors g with s_{p,g} > 0, and
p_ii = 0 (no self-loops). z is fitted per supplier sector. Ensemble weights are w_ij = s_out_i * x_in_j / (w_tot * p_ij).

See _common.py for the input format (column roles); IOGM also needs 'customer_sector'.

Created on Fri Sep  1 13:12:02 2023

@author: massi
"""

from pathlib import Path
import warnings

import polars as pl

from _common import (BASE_ROLES, SUPPLIER, CUSTOMER, SUPPLIER_SECTOR, CUSTOMER_SECTOR, WEIGHT,
                     prepare_edgelist, sector_list, strengths_by_sector, self_pairs, solve_z,
                     link_probabilities, ensemble_weights, id_column_names, prob_edgelist_path,
                     write_pair_edgelist, run_parallel, sample_ensemble)

PREFIX = "IOGM_prob_edgelist"


def IO_pij_sector(p, ids_out, s_out, ids_in, x_in, L, out_dir, id_names, weights):
    """
    Fits the z of sector p and writes the probability edgelist of all its candidate pairs.

    Args:
        p (str): Supplier sector code.
        ids_out (polars.Series): IDs of the supplier firms of sector p.
        s_out (numpy.ndarray): Out-strengths of the suppliers on the links of sector p.
        ids_in (polars.Series): IDs of the candidate customer firms.
        x_in (numpy.ndarray): Rescaled in-strengths s_in_j * s_{p,g_j} / s_{g_j}^in.
        L (int): Number of links of sector p.
        out_dir (Path): Output folder.
        id_names (tuple): Output names of the supplier and customer ID columns.
        weights (bool): Whether to add the ensemble weights column 'w_ij'.

    Returns:
        dict: Fit report of the sector (see IO_scGM).
              Output file: '{out_dir}/IOGM_prob_edgelist_{p}.parquet' with the supplier and
              customer ID columns, 'p_ij' (and 'w_ij').
    """
    diag = self_pairs(ids_out, ids_in)
    z, info = solve_z([(s_out, x_in, diag)], L)
    p_mat = link_probabilities(z, s_out, x_in, diag)
    columns = {"p_ij": p_mat}
    if weights:
        columns["w_ij"] = ensemble_weights(p_mat, s_out, x_in, s_out.sum())
    write_pair_edgelist(prob_edgelist_path(out_dir, PREFIX, p), ids_out, ids_in, id_names, **columns)
    return {"sector": p, "n_out": s_out.size, "n_in": x_in.size, "z": z, **info}


def _layer_inputs(edge_df, sectors):
    """Generator of (p, ids_out, s_out, ids_in, x_in, L) for every sector in sectors."""
    out = strengths_by_sector(edge_df, SUPPLIER, sectors)
    counts = dict(edge_df.group_by(SUPPLIER_SECTOR).len().iter_rows())

    # Customers: total in-strength and share of the inflow of their own sector (s_in_j / s_g^in)
    customers = (edge_df.group_by(CUSTOMER, maintain_order=True)
                 .agg(pl.col(CUSTOMER_SECTOR).first(), pl.col(WEIGHT).sum().alias("s_in"))
                 .with_columns((pl.col("s_in") / pl.col("s_in").sum().over(CUSTOMER_SECTOR)).alias("share")))
    # Sector-to-sector flows s_{p,g}
    flows = (edge_df.filter(pl.col(SUPPLIER_SECTOR).is_in(sectors))
             .group_by([SUPPLIER_SECTOR, CUSTOMER_SECTOR]).agg(pl.col(WEIGHT).sum().alias("s_pg"))
             .partition_by(SUPPLIER_SECTOR, as_dict=True, include_key=False))

    for p in sectors:
        cand = customers.join(flows[(p,)], on=CUSTOMER_SECTOR, how="inner", maintain_order="left")
        x_in = (cand["share"] * cand["s_pg"]).to_numpy()
        yield (p, *out[p], cand[CUSTOMER], x_in, counts[p])


def IO_scGM(edge_df, columns, out_dir="IOGM_output", weights=True, n_jobs=-1):
    """
    Fits the IOGM (one z per supplier sector) and writes one probability edgelist per
    sector, in parallel over sectors. Sectors are all the distinct codes in the column
    mapped to 'supplier_sector'.

    Args:
        edge_df (polars.DataFrame or pandas.DataFrame): Firm-level edgelist, one row per link.
        columns (dict): Mapping {role: column name in edge_df} for the roles 'supplier',
                        'customer', 'supplier_sector', 'customer_sector' and 'weight'
                        (see _common.py).
        out_dir (str or Path): Output folder, created if needed.
        weights (bool): Whether to add the ensemble weights column 'w_ij'.
        n_jobs (int): Number of parallel jobs (-1 = all cores).

    Returns:
        polars.DataFrame: Fit report, one row per sector, also saved as
                          '{out_dir}/IOGM_fit_report.csv'.
    """
    edge_df = prepare_edgelist(edge_df, columns, roles=(*BASE_ROLES, CUSTOMER_SECTOR))
    sectors = sector_list(edge_df)
    id_names = id_column_names(columns)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = run_parallel(IO_pij_sector,
                        ((*args, out_dir, id_names, weights) for args in _layer_inputs(edge_df, sectors)),
                        n_jobs)
    report = pl.DataFrame(rows)
    report.write_csv(out_dir / "IOGM_fit_report.csv")
    if (report["rel_err_L"] > 1e-6).any():
        warnings.warn("Some sectors have a relative error on L above 1e-6, see IOGM_fit_report.csv")
    return report


def IO_network_sampling(out_dir="IOGM_output", n_samples=1000, seed=None, n_jobs=-1):
    """
    Samples n_samples binary networks from the IOGM ensemble for every sector fitted in
    out_dir, in parallel. Storage layout is the same as SCGM.network_sampling, with prefix
    'IOGM_prob_edgelist'.
    """
    sample_ensemble(out_dir, PREFIX, n_samples, seed, n_jobs)
