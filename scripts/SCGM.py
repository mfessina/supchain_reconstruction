# -*- coding: utf-8 -*-
"""
Stripe-Corrected Gravity Model (SCGM).

Every supplier sector defines a bipartite layer between the firms of that sector and
their customers. The probability that supplier i is linked to customer j is

    p_ij = z * s_out_i * s_in_j / (1 + z * s_out_i * s_in_j)

with strengths s computed on the links of the layer, and p_ii = 0 (no self-loops). z is
fitted so that the expected number of links equals the observed one, either per sector
(mode='sector') or on the full network (mode='full'). Ensemble weights are
w_ij = s_out_i * s_in_j / (w_tot * p_ij).

See _common.py for the input format (column roles).

Created on Tue Mar 28 12:09:16 2023

@author: massi
"""

from pathlib import Path
import warnings

import polars as pl

from _common import (SUPPLIER, CUSTOMER, SUPPLIER_SECTOR, prepare_edgelist, sector_list,
                     strengths_by_sector, self_pairs, solve_z, link_probabilities, ensemble_weights,
                     id_column_names, prob_edgelist_path, write_pair_edgelist, run_parallel,
                     sample_ensemble)

PREFIX = "SCGM_prob_edgelist"

MODES = ("sector", "full")


# ============================================================================
# MODEL SOLVED AT THE SECTOR LEVEL: ONE Z PER SECTOR FIXING ITS LINK DENSITY
# ============================================================================

def pij_sector(p, ids_out, s_out, ids_in, s_in, L, out_dir, id_names, weights):
    """
    Fits the z of sector p and writes the probability edgelist of all its firm pairs.

    Args:
        p (str): Sector code.
        ids_out, ids_in (polars.Series): IDs of the supplier and customer firms of the layer.
        s_out, s_in (numpy.ndarray): Out-strengths of the suppliers and in-strengths of the
                                     customers, computed on the links of sector p.
        L (int): Number of links of sector p.
        out_dir (Path): Output folder.
        id_names (tuple): Output names of the supplier and customer ID columns.
        weights (bool): Whether to add the ensemble weights column 'w_ij'.

    Returns:
        dict: Fit report of the sector (see scGM).
              Output file: '{out_dir}/SCGM_prob_edgelist_{p}.parquet' with the supplier and
              customer ID columns, 'p_ij' (and 'w_ij').
    """
    diag = self_pairs(ids_out, ids_in)
    z, info = solve_z([(s_out, s_in, diag)], L)
    p_mat = link_probabilities(z, s_out, s_in, diag)
    columns = {"p_ij": p_mat}
    if weights:
        columns["w_ij"] = ensemble_weights(p_mat, s_out, s_in, s_out.sum())
    write_pair_edgelist(prob_edgelist_path(out_dir, PREFIX, p), ids_out, ids_in, id_names, **columns)
    return {"sector": p, "n_out": s_out.size, "n_in": s_in.size, "z": z, **info}


# ============================================================================
# MODEL SOLVED ON THE FULL NETWORK: ONE SINGLE Z FIXING THE FULL DENSITY
# ============================================================================

def pij_full(p, ids_out, s_out, ids_in, s_in, L, out_dir, id_names, weights, z):
    """
    Writes the probability edgelist of sector p using the z fitted on the full network.
    Arguments and output are the same as pij_sector, with z the global parameter. The
    sector's expected number of links is reported but not fixed: only the total is.
    """
    diag = self_pairs(ids_out, ids_in)
    p_mat = link_probabilities(z, s_out, s_in, diag)
    columns = {"p_ij": p_mat}
    if weights:
        columns["w_ij"] = ensemble_weights(p_mat, s_out, s_in, s_out.sum())
    write_pair_edgelist(prob_edgelist_path(out_dir, PREFIX, p), ids_out, ids_in, id_names, **columns)
    return {"sector": p, "n_out": s_out.size, "n_in": s_in.size, "z": z,
            "n_pairs": p_mat.size - diag[0].size, "L": L, "expected_L": float(p_mat.sum())}


# ============================================================================
# FUNCTIONS DEFINED FOR BOTH MODEL CASES
# ============================================================================

def _layer_inputs(edge_df, sectors):
    """Per-sector strengths and link counts: {p: (ids_out, s_out, ids_in, s_in, L)}."""
    out = strengths_by_sector(edge_df, SUPPLIER, sectors)
    inn = strengths_by_sector(edge_df, CUSTOMER, sectors)
    counts = dict(edge_df.filter(pl.col(SUPPLIER_SECTOR).is_in(sectors))
                  .group_by(SUPPLIER_SECTOR).len().iter_rows())
    return {p: (*out[p], *inn[p], counts[p]) for p in sectors}


def scGM(edge_df, columns, mode="sector", out_dir="SCGM_output", weights=True, n_jobs=-1):
    """
    Fits the SCGM and writes one probability edgelist per supplier sector, in parallel over
    sectors. Sectors are all the distinct codes in the column mapped to 'supplier_sector'.

    Args:
        edge_df (polars.DataFrame or pandas.DataFrame): Firm-level edgelist, one row per link.
        columns (dict): Mapping {role: column name in edge_df} for the roles 'supplier',
                        'customer', 'supplier_sector' and 'weight' (see _common.py).
        mode (str): 'sector' for one z per sector, 'full' for a single z on the whole network.
        out_dir (str or Path): Output folder, created if needed.
        weights (bool): Whether to add the ensemble weights column 'w_ij'.
        n_jobs (int): Number of parallel jobs (-1 = all cores).

    Returns:
        polars.DataFrame: Fit report, one row per sector, also saved as
                          '{out_dir}/SCGM_fit_report.csv'. Columns:
                          - mode='sector': sector, n_out, n_in, z, n_pairs, L, expected_L,
                            rel_err_L, n_evals, status ('solved', or 'complete' if p_ij = 1
                            for all pairs)
                          - mode='full': sector, n_out, n_in, z, n_pairs, L, expected_L, plus
                            the global fit (same on every row): L_total, expected_L_total,
                            rel_err_L_total, n_evals, status
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    edge_df = prepare_edgelist(edge_df, columns)
    sectors = sector_list(edge_df)
    id_names = id_column_names(columns)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs = _layer_inputs(edge_df, sectors)

    if mode == "sector":
        rows = run_parallel(pij_sector, ((p, *inputs[p], out_dir, id_names, weights) for p in sectors),
                            n_jobs)
        report = pl.DataFrame(rows)
        if (report["rel_err_L"] > 1e-6).any():
            warnings.warn("Some sectors have a relative error on L above 1e-6, see SCGM_fit_report.csv")
    else:
        layers = [(inputs[p][1], inputs[p][3], self_pairs(inputs[p][0], inputs[p][2])) for p in sectors]
        L = sum(inputs[p][4] for p in sectors)
        z, info = solve_z(layers, L)
        print(f"Global z = {z:.6e} (expected links {info['expected_L']:.6g} vs observed {L}, "
              f"relative error {info['rel_err_L']:.2e}, {info['n_evals']} evaluations)")
        rows = run_parallel(pij_full, ((p, *inputs[p], out_dir, id_names, weights, z) for p in sectors),
                            n_jobs)
        report = pl.DataFrame(rows).with_columns(
            L_total=pl.lit(L), expected_L_total=pl.lit(info["expected_L"]),
            rel_err_L_total=pl.lit(info["rel_err_L"]), n_evals=pl.lit(info["n_evals"]),
            status=pl.lit(info["status"]))
        if info["rel_err_L"] > 1e-6:
            warnings.warn("The relative error on the total L is above 1e-6, see SCGM_fit_report.csv")

    report.write_csv(out_dir / "SCGM_fit_report.csv")
    return report


def wij(p, ids_out, s_out, ids_in, s_in, L, out_dir, id_names):
    """
    Adds (or overwrites) the ensemble weights column 'w_ij' of an existing probability
    edgelist '{out_dir}/SCGM_prob_edgelist_{p}.parquet':
    w_ij = s_out_i * s_in_j / (w_tot * p_ij) when p_ij != 0, otherwise 0.
    """
    path = prob_edgelist_path(out_dir, PREFIX, p)
    sup_col, cus_col = id_names
    w_tot = s_out.sum()
    sample = (pl.read_parquet(path).drop("w_ij", strict=False)
              .join(pl.DataFrame({sup_col: ids_out, "s_out": s_out}), on=sup_col, how="left", maintain_order="left")
              .join(pl.DataFrame({cus_col: ids_in, "s_in": s_in}), on=cus_col, how="left", maintain_order="left"))
    sample = sample.with_columns(
        pl.when(pl.col("p_ij") > 0)
        .then(pl.col("s_out") * pl.col("s_in") / (w_tot * pl.col("p_ij")))
        .otherwise(0.0).alias("w_ij")
    ).drop("s_out", "s_in")
    sample.write_parquet(path)


def scGM_weights(edge_df, columns, out_dir="SCGM_output", n_jobs=-1):
    """
    Adds the ensemble weights 'w_ij' to probability edgelists produced by scGM with
    weights=False. Not needed otherwise, since scGM computes the weights directly.
    Arguments are the same as scGM.
    """
    edge_df = prepare_edgelist(edge_df, columns)
    sectors = sector_list(edge_df)
    inputs = _layer_inputs(edge_df, sectors)
    run_parallel(wij, ((p, *inputs[p], out_dir, id_column_names(columns)) for p in sectors), n_jobs)


def network_sampling(out_dir="SCGM_output", n_samples=1000, seed=None, n_jobs=-1):
    """
    Samples n_samples binary networks from the SCGM ensemble for every sector fitted in
    out_dir, in parallel.

    Samples of sector p are stored in '{out_dir}/SCGM_prob_edgelist_{p}_samples/' as
    'SCGM_prob_edgelist_{p}_sample_{i}.npz' (i from 0 to n_samples-1): sparse boolean
    (1 x n_pairs) matrices whose k-th entry tells whether the k-th row of
    'SCGM_prob_edgelist_{p}.parquet' is a realised link.

    Args:
        out_dir (str or Path): Folder containing the probability edgelists.
        n_samples (int): Number of samples per sector.
        seed (int, optional): Seed for reproducible sampling.
        n_jobs (int): Number of parallel jobs (-1 = all cores).
    """
    sample_ensemble(out_dir, PREFIX, n_samples, seed, n_jobs)
