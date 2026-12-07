# -*- coding: utf-8 -*-
"""
Density-Corrected Gravity Model (DCGM).

Single-layer model: the probability that supplier i is linked to customer j is

    p_ij = z * s_out_i * s_in_j / (1 + z * s_out_i * s_in_j)

with strengths computed on the whole network, p_ii = 0 (no self-loops) and a single z
fixing the total number of links. Results are written per supplier sector (suppliers of
the sector x all customers).
Ensemble weights are w_ij = s_out_i * s_in_j / (w_tot * p_ij), with w_tot the total weight.

See _common.py for the input format (column roles).

Created on Wed Oct 11 14:55:07 2023

@author: massi
"""

from pathlib import Path
import warnings

import polars as pl

from _common import (SUPPLIER, CUSTOMER, WEIGHT, prepare_edgelist, sector_list,
                     strengths_by_sector, global_strengths, self_pairs, solve_z, link_probabilities,
                     ensemble_weights, id_column_names, prob_edgelist_path, write_pair_edgelist,
                     run_parallel, sample_ensemble)

PREFIX = "DCGM_prob_edgelist"


def pij(p, ids_out, s_out, ids_in, s_in, z, w_tot, out_dir, id_names, weights):
    """
    Writes the probability edgelist between the suppliers of sector p and all customers.

    Args:
        p (str): Supplier sector code.
        ids_out (polars.Series): IDs of the supplier firms of sector p.
        s_out (numpy.ndarray): Out-strengths of those suppliers (whole network).
        ids_in (polars.Series): IDs of all customer firms in the network.
        s_in (numpy.ndarray): In-strengths of all customers (whole network).
        z (float): Global z parameter.
        w_tot (float): Total weight of the network.
        out_dir (Path): Output folder.
        id_names (tuple): Output names of the supplier and customer ID columns.
        weights (bool): Whether to add the ensemble weights column 'w_ij'.

    Returns:
        dict: Sector summary: sector, n_out, n_in, n_pairs, expected_L.
              Output file: '{out_dir}/DCGM_prob_edgelist_{p}.parquet' with the supplier and
              customer ID columns, 'p_ij' (and 'w_ij').
    """
    diag = self_pairs(ids_out, ids_in)
    p_mat = link_probabilities(z, s_out, s_in, diag)
    columns = {"p_ij": p_mat}
    if weights:
        columns["w_ij"] = ensemble_weights(p_mat, s_out, s_in, w_tot)
    write_pair_edgelist(prob_edgelist_path(out_dir, PREFIX, p), ids_out, ids_in, id_names, **columns)
    return {"sector": p, "n_out": s_out.size, "n_in": s_in.size,
            "n_pairs": p_mat.size - diag[0].size, "expected_L": float(p_mat.sum())}


def dcGM(edge_df, columns, out_dir="DCGM_output", weights=True, n_jobs=-1):
    """
    Fits the global z of the DCGM on the whole network and writes one probability edgelist
    per supplier sector, in parallel over sectors. Sectors (the distinct codes in the column
    mapped to 'supplier_sector') are only used to split the output into files.

    Args:
        edge_df (polars.DataFrame or pandas.DataFrame): Firm-level edgelist, one row per link.
        columns (dict): Mapping {role: column name in edge_df} for the roles 'supplier',
                        'customer', 'supplier_sector' and 'weight' (see _common.py).
        out_dir (str or Path): Output folder, created if needed.
        weights (bool): Whether to add the ensemble weights column 'w_ij'.
        n_jobs (int): Number of parallel jobs (-1 = all cores).

    Returns:
        polars.DataFrame: Per-sector summary, also saved as '{out_dir}/DCGM_fit_report.csv'.
                          Columns: sector, n_out, n_in, n_pairs, expected_L, plus the global
                          fit (same on every row): z, L_total, expected_L_total,
                          rel_err_L_total, n_evals, status.
    """
    edge_df = prepare_edgelist(edge_df, columns)
    sectors = sector_list(edge_df)
    id_names = id_column_names(columns)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ids_out_all, s_out_all = global_strengths(edge_df, SUPPLIER)
    ids_in, s_in = global_strengths(edge_df, CUSTOMER)
    z, info = solve_z([(s_out_all, s_in, self_pairs(ids_out_all, ids_in))], edge_df.height)
    print(f"Global z = {z:.6e} (expected links {info['expected_L']:.6g} vs observed {info['L']}, "
          f"relative error {info['rel_err_L']:.2e}, {info['n_evals']} evaluations)")
    if info["rel_err_L"] > 1e-6:
        warnings.warn("The relative error on the total L is above 1e-6, see DCGM_fit_report.csv")

    w_tot = float(edge_df[WEIGHT].sum())
    out = strengths_by_sector(edge_df, SUPPLIER, sectors)
    rows = run_parallel(pij, ((p, *out[p], ids_in, s_in, z, w_tot, out_dir, id_names, weights)
                              for p in sectors), n_jobs)
    report = pl.DataFrame(rows).with_columns(
        z=pl.lit(z), L_total=pl.lit(info["L"]), expected_L_total=pl.lit(info["expected_L"]),
        rel_err_L_total=pl.lit(info["rel_err_L"]),
        n_evals=pl.lit(info["n_evals"]), status=pl.lit(info["status"]))
    report.write_csv(out_dir / "DCGM_fit_report.csv")
    return report


def network_sampling(out_dir="DCGM_output", n_samples=1000, seed=None, n_jobs=-1):
    """
    Samples n_samples binary networks from the DCGM ensemble for every sector fitted in
    out_dir, in parallel. Storage layout is the same as SCGM.network_sampling, with prefix
    'DCGM_prob_edgelist'.
    """
    sample_ensemble(out_dir, PREFIX, n_samples, seed, n_jobs)
