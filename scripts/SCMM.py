# -*- coding: utf-8 -*-
"""
Stripe-Corrected Maximum Entropy Model (SCMM).

For every supplier sector, the expected weight between supplier i and customer j is

    w_ij = s_out_i * s_in_j / w_tot

with strengths and total weight w_tot computed on the links of the sector (no fitting needed),
and no self-loops (pairs with i == j are not written).

See _common.py for the input format (column roles).

Created on Wed Oct 11 17:18:11 2023

@author: massi
"""

from pathlib import Path

import numpy as np
import polars as pl

from _common import (SUPPLIER, CUSTOMER, prepare_edgelist, sector_list, strengths_by_sector,
                     self_pairs, id_column_names, prob_edgelist_path, write_pair_edgelist,
                     run_parallel)

PREFIX = "SCMM_edgelist"


def pij(p, ids_out, s_out, ids_in, s_in, out_dir, id_names):
    """
    Writes the MaxEnt expected weights of all firm pairs of sector p.

    Returns:
        dict: Sector summary: sector, n_out, n_in, n_pairs, w_tot.
              Output file: '{out_dir}/SCMM_edgelist_{p}.parquet' with the supplier and
              customer ID columns and 'w_ij'.
    """
    w_tot = s_out.sum()
    w_mat = np.multiply.outer(s_out, s_in) / w_tot
    write_pair_edgelist(prob_edgelist_path(out_dir, PREFIX, p), ids_out, ids_in, id_names, w_ij=w_mat)
    n_pairs = w_mat.size - self_pairs(ids_out, ids_in)[0].size
    return {"sector": p, "n_out": s_out.size, "n_in": s_in.size, "n_pairs": n_pairs, "w_tot": w_tot}


def SCMaxEnt(edge_df, columns, out_dir="SCMM_output", n_jobs=-1):
    """
    Computes the SCMM expected weights for every supplier sector (the distinct codes in the
    column mapped to 'supplier_sector'), in parallel, and writes one edgelist per sector.

    Args:
        edge_df (polars.DataFrame or pandas.DataFrame): Firm-level edgelist, one row per link.
        columns (dict): Mapping {role: column name in edge_df} for the roles 'supplier',
                        'customer', 'supplier_sector' and 'weight' (see _common.py).
        out_dir (str or Path): Output folder, created if needed.
        n_jobs (int): Number of parallel jobs (-1 = all cores).

    Returns:
        polars.DataFrame: Per-sector summary, also saved as '{out_dir}/SCMM_report.csv'.
    """
    edge_df = prepare_edgelist(edge_df, columns)
    sectors = sector_list(edge_df)
    id_names = id_column_names(columns)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    out = strengths_by_sector(edge_df, SUPPLIER, sectors)
    inn = strengths_by_sector(edge_df, CUSTOMER, sectors)
    rows = run_parallel(pij, ((p, *out[p], *inn[p], out_dir, id_names) for p in sectors), n_jobs)
    report = pl.DataFrame(rows)
    report.write_csv(out_dir / "SCMM_report.csv")
    return report
