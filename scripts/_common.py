# -*- coding: utf-8 -*-
"""
Shared utilities for the reconstruction models in this folder (SCGM, IOGM, DCGM, SCMM):
data loading and validation, the z solver, probability edgelist I/O, parallel execution
and ensemble sampling.

The models take as input a firm-level edgelist, i.e. one row per supplier-customer link,
and a mapping that tells which column of the edgelist plays each of these roles:

    - 'supplier':        ID of the selling firm (source of the link)
    - 'customer':        ID of the buying firm (target of the link)
    - 'supplier_sector': sector code of the supplier. Any classification (ISIC, NACE,
                         ATECO, ...) at any level of detail can be used
    - 'customer_sector': sector code of the customer (needed by IOGM only)
    - 'weight':          value of the link (e.g. transaction amount), strictly positive

Internally, columns are renamed to the role names above. Output edgelists use the
original column names of the supplier and customer IDs.
"""

from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as scp
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.special import expit

SUPPLIER, CUSTOMER = "supplier", "customer"
SUPPLIER_SECTOR, CUSTOMER_SECTOR = "supplier_sector", "customer_sector"
WEIGHT = "weight"
BASE_ROLES = (SUPPLIER, CUSTOMER, SUPPLIER_SECTOR, WEIGHT)
_TEXT_ROLES = (SUPPLIER, CUSTOMER, SUPPLIER_SECTOR, CUSTOMER_SECTOR)

# Maximum number of matrix entries materialised at once when evaluating the z equation.
_CHUNK_ELEMENTS = 2**22


# ============================================================================
# DATA LOADING AND VALIDATION
# ============================================================================

def load_edgelist(path, columns):
    """
    Loads a firm-level edgelist from a .csv or .parquet file.

    Firm IDs and sector codes are read as text, so that codes such as '01.11' or IDs with
    leading zeros are preserved exactly.

    Args:
        path (str or Path): Path of the edgelist file (.csv or .parquet).
        columns (dict): Mapping {role: column name in the file}, see the module docstring.

    Returns:
        polars.DataFrame: The edgelist, with its original column names.
    """
    path = Path(path)
    text_cols = [columns[r] for r in _TEXT_ROLES if r in columns]
    if path.suffix.lower() == ".parquet":
        df = pl.read_parquet(path)
    elif path.suffix.lower() == ".csv":
        header = pl.read_csv(path, n_rows=0).columns
        df = pl.read_csv(path, schema_overrides={c: pl.String for c in text_cols if c in header})
    else:
        raise ValueError(f"Unsupported file format '{path.suffix}' (use .csv or .parquet)")
    return df


def as_polars(edge_df):
    """Returns `edge_df` as a polars DataFrame (pandas input is converted column by column)."""
    if isinstance(edge_df, pl.DataFrame):
        return edge_df
    return pl.DataFrame({c: edge_df[c].to_numpy() for c in edge_df.columns})


def prepare_edgelist(edge_df, columns, roles=BASE_ROLES):
    """
    Selects the columns playing the given roles, renames them to the role names, casts
    IDs and sector codes to text and validates the result.

    Checks: every role is mapped to an existing column, no missing values, strictly
    positive weights, no duplicated (supplier, customer) pairs, no self-loops, every
    supplier belongs to a single supplier sector and, if 'customer_sector' is among the
    roles, every customer belongs to a single customer sector.

    Args:
        edge_df (polars.DataFrame or pandas.DataFrame): The edgelist.
        columns (dict): Mapping {role: column name in edge_df}.
        roles (tuple): Roles required by the model.

    Returns:
        polars.DataFrame: Edgelist with one column per role, named after the role.
    """
    edge_df = as_polars(edge_df)
    unmapped = [r for r in roles if r not in columns]
    if unmapped:
        raise ValueError(f"No column is mapped to the roles {unmapped}; add them to the columns mapping")
    absent = {r: columns[r] for r in roles if columns[r] not in edge_df.columns}
    if absent:
        raise ValueError(f"Mapped columns not found in the edgelist: {absent}. "
                         f"Available columns: {edge_df.columns}")

    df = edge_df.select([pl.col(columns[r]).alias(r) for r in roles])
    df = df.with_columns([pl.col(r).cast(pl.String) for r in roles if r in _TEXT_ROLES])

    null_counts = {columns[r]: df[r].null_count() for r in roles if df[r].null_count() > 0}
    if null_counts:
        raise ValueError(f"Edgelist contains missing values: {null_counts}")
    n_nonpositive = df.filter(pl.col(WEIGHT) <= 0).height
    if n_nonpositive:
        raise ValueError(f"{n_nonpositive} links have a non-positive weight ('{columns[WEIGHT]}'); "
                         f"weights must be > 0")
    n_dup = df.height - df.select(SUPPLIER, CUSTOMER).unique().height
    if n_dup:
        raise ValueError(f"{n_dup} duplicated supplier-customer pairs found; aggregate them first")
    n_loops = df.filter(pl.col(SUPPLIER) == pl.col(CUSTOMER)).height
    if n_loops:
        raise ValueError(f"{n_loops} self-loops (supplier == customer) found; remove them first")
    unique_sector_of = [(SUPPLIER, SUPPLIER_SECTOR)]
    if CUSTOMER_SECTOR in roles:
        unique_sector_of.append((CUSTOMER, CUSTOMER_SECTOR))
    for firm_role, sector_role in unique_sector_of:
        n_multi = (df.group_by(firm_role).agg(pl.col(sector_role).n_unique())
                   .filter(pl.col(sector_role) > 1).height)
        if n_multi:
            raise ValueError(f"{n_multi} firms in '{columns[firm_role]}' are associated with more "
                             f"than one sector in '{columns[sector_role]}'")
    return df


def sector_list(edge_df):
    """Returns the sorted list of supplier sector codes in a prepared edgelist."""
    return edge_df[SUPPLIER_SECTOR].unique().sort().to_list()


def strengths_by_sector(edge_df, firm_role, sectors):
    """
    Computes the strength (sum of weights) of every firm in the `firm_role` column,
    separately for each supplier sector.

    Returns:
        dict: {sector: (ids, strengths)} with ids a polars.Series and strengths a numpy
              array, in order of first appearance in the edgelist.
    """
    s = (edge_df.filter(pl.col(SUPPLIER_SECTOR).is_in(sectors))
         .group_by([SUPPLIER_SECTOR, firm_role], maintain_order=True)
         .agg(pl.col(WEIGHT).sum()))
    parts = s.partition_by(SUPPLIER_SECTOR, as_dict=True, include_key=False)
    return {key[0]: (df[firm_role], df[WEIGHT].to_numpy()) for key, df in parts.items()}


def global_strengths(edge_df, firm_role):
    """Returns (ids, strengths) of every firm in `firm_role` computed on the whole edgelist."""
    s = edge_df.group_by(firm_role, maintain_order=True).agg(pl.col(WEIGHT).sum())
    return s[firm_role], s[WEIGHT].to_numpy()


# ============================================================================
# Z SOLVER
# ============================================================================

def self_pairs(ids_out, ids_in):
    """
    Positions of the self-pairs of a layer, i.e. the (row, column) indices with
    ids_out[row] == ids_in[col] (a firm that is both a supplier and a customer of the layer).

    Returns:
        tuple: (rows, cols) numpy integer arrays.
    """
    idx = pl.DataFrame([ids_out.alias("id"), pl.Series("row", np.arange(ids_out.len()))]).join(
        pl.DataFrame([ids_in.alias("id"), pl.Series("col", np.arange(ids_in.len()))]), on="id")
    return idx["row"].to_numpy(), idx["col"].to_numpy()


def expected_links(log_z, layers):
    """
    Expected number of links sum_{i != j} z*x_ij / (1 + z*x_ij), with x_ij = x_out_i * x_in_j,
    summed over all layers. Evaluated in log space and in row chunks, so that it is
    numerically stable and never materialises more than _CHUNK_ELEMENTS entries at once.

    Args:
        log_z (float): Natural logarithm of z.
        layers (list): List of (log_x_out, log_x_in, (rows, cols)) per layer, with
                       (rows, cols) the self-pairs of the layer (see self_pairs).
    """
    total = 0.0
    for log_out, log_in, (rows, cols) in layers:
        step = max(1, _CHUNK_ELEMENTS // log_in.size)
        for start in range(0, log_out.size, step):
            total += np.sum(expit(log_z + np.add.outer(log_out[start:start + step], log_in)))
        total -= np.sum(expit(log_z + log_out[rows] + log_in[cols]))
    return total


def solve_z(layers, L, xtol=1e-12):
    """
    Finds the z that fixes the expected number of links to L, i.e. solves
    sum_{i != j} z*x_ij / (1 + z*x_ij) = L. Self-pairs are excluded from the sum and from
    the number of pairs.

    The left-hand side is continuous and strictly increasing in log(z), going from 0 to
    the number of pairs, so for 0 < L < n_pairs the solution exists, is unique and is
    found by bracketed root finding (scipy.optimize.brentq) on log(z). No fixed number
    of iterations is needed: the solver stops when log(z) is determined to within xtol,
    which bounds the relative error on L by roughly xtol.

    If L equals the number of pairs (fully connected layer) no finite z exists: z = inf
    is returned and every pair gets p_ij = 1.

    Args:
        layers (list): List of (x_out, x_in, (rows, cols)) per layer sharing the same z, with
                       x_out, x_in numpy arrays of strictly positive strengths and
                       (rows, cols) the self-pairs of the layer (see self_pairs).
        L (int): Observed number of links in the layers.
        xtol (float): Absolute tolerance on log(z).

    Returns:
        tuple: (z, info) where info is a dict with keys 'n_pairs', 'L', 'expected_L',
               'rel_err_L', 'n_evals', 'status' ('solved' or 'complete').
    """
    log_layers = [(np.log(x_out), np.log(x_in), diag) for x_out, x_in, diag in layers]
    n_pairs = sum(x_out.size * x_in.size - diag[0].size for x_out, x_in, diag in layers)
    info = {"n_pairs": n_pairs, "L": L}

    if L == n_pairs:
        info.update(expected_L=float(n_pairs), rel_err_L=0.0, n_evals=0, status="complete")
        return np.inf, info
    if not 0 < L < n_pairs:
        raise ValueError(f"L={L} is not achievable with {n_pairs} possible pairs")

    max_log = max(lo.max() + li.max() for lo, li, _ in log_layers)
    min_log = min(lo.min() + li.min() for lo, li, _ in log_layers)
    # At the lower bound every z*x_ij <= e^-40, at the upper bound every z*x_ij >= e^40.
    lower, upper = -max_log - 40.0, -min_log + 40.0

    n_evals = 0

    def residual(log_z):
        nonlocal n_evals
        n_evals += 1
        return expected_links(log_z, log_layers) - L

    log_z = brentq(residual, lower, upper, xtol=xtol, rtol=4 * np.finfo(float).eps, maxiter=500)
    expected = expected_links(log_z, log_layers)
    info.update(expected_L=expected, rel_err_L=abs(expected - L) / L, n_evals=n_evals, status="solved")
    return float(np.exp(log_z)), info


def link_probabilities(z, x_out, x_in, diag):
    """
    Matrix of p_ij = z*x_out_i*x_in_j / (1 + z*x_out_i*x_in_j) (all ones if z is inf),
    with p_ij = 0 on the self-pairs diag = (rows, cols).
    """
    if np.isinf(z):
        p_mat = np.ones((x_out.size, x_in.size))
    else:
        p_mat = expit(np.log(z) + np.add.outer(np.log(x_out), np.log(x_in)))
    p_mat[diag] = 0.0
    return p_mat


def ensemble_weights(p_mat, x_out, x_in, w_tot):
    """Matrix of ensemble weights w_ij = x_out_i*x_in_j / (w_tot*p_ij), 0 where p_ij = 0."""
    num = np.multiply.outer(x_out, x_in)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p_mat > 0, num / (w_tot * p_mat), 0.0)


# ============================================================================
# PROBABILITY EDGELIST I/O
# ============================================================================

def id_column_names(columns):
    """Output names of the supplier and customer ID columns (their names in the input)."""
    return columns[SUPPLIER], columns[CUSTOMER]


def prob_edgelist_path(out_dir, prefix, p):
    """Path of the probability edgelist of sector p."""
    return Path(out_dir) / f"{prefix}_{p}.parquet"


def samples_dir(out_dir, prefix, p):
    """Folder holding the samples of sector p."""
    return Path(out_dir) / f"{prefix}_{p}_samples"


def fitted_sectors(out_dir, prefix):
    """Sorted list of the sectors that have a probability edgelist in out_dir."""
    start = len(prefix) + 1
    return sorted(f.stem[start:] for f in Path(out_dir).glob(f"{prefix}_*.parquet"))


def write_pair_edgelist(path, ids_out, ids_in, id_names, **matrices):
    """
    Writes all supplier-customer pairs of a layer except self-pairs (same firm on both
    sides), together with any number of (n_out x n_in) matrices flattened into columns,
    to a Parquet file.

    Args:
        path (Path): Output file.
        ids_out (polars.Series): IDs of the supplier firms (matrix rows).
        ids_in (polars.Series): IDs of the customer firms (matrix columns).
        id_names (tuple): Output names of the supplier and customer ID columns.
        **matrices: Column name -> numpy array of shape (n_out, n_in).
    """
    n_out, n_in = ids_out.len(), ids_in.len()
    df = pl.DataFrame({
        id_names[0]: ids_out.gather(np.repeat(np.arange(n_out), n_in)),
        id_names[1]: ids_in.gather(np.tile(np.arange(n_in), n_out)),
        **{name: mat.ravel() for name, mat in matrices.items()},
    }).filter(pl.col(id_names[0]) != pl.col(id_names[1]))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(path)


# ============================================================================
# PARALLEL EXECUTION AND SAMPLING
# ============================================================================

def run_parallel(func, args_iter, n_jobs=-1):
    """Runs func(*args) for every tuple in args_iter with joblib and returns the results."""
    return Parallel(n_jobs=n_jobs)(delayed(func)(*args) for args in args_iter)


def sample_layer(p, out_dir, prefix, n_samples, seed_seq):
    """
    Draws n_samples independent realisations of the binary layer of sector p from the
    probability edgelist '{prefix}_{p}.parquet' in out_dir.

    Each realisation is saved as '{prefix}_{p}_samples/{prefix}_{p}_sample_{i}.npz', a
    sparse boolean (1 x n_pairs) CSR matrix whose entry k is True if the k-th pair of the
    probability edgelist is realised. The corresponding firm IDs and weights are found in
    the same row of the probability edgelist.
    """
    probs = pl.read_parquet(prob_edgelist_path(out_dir, prefix, p), columns=["p_ij"])["p_ij"].to_numpy()
    folder = samples_dir(out_dir, prefix, p)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_seq)
    for i in range(n_samples):
        realised = probs > rng.random(probs.size)
        scp.save_npz(folder / f"{prefix}_{p}_sample_{i}.npz", scp.csr_matrix(realised.reshape(1, -1)))


def sample_ensemble(out_dir, prefix, n_samples=1000, seed=None, n_jobs=-1):
    """
    Samples n_samples networks for every sector with a probability edgelist in out_dir,
    in parallel over sectors.

    Every sector gets an independent random stream spawned from `seed`, so results are
    reproducible for a given seed and set of fitted sectors (seed=None draws fresh entropy).
    """
    sectors = fitted_sectors(out_dir, prefix)
    if not sectors:
        raise ValueError(f"No probability edgelists '{prefix}_*.parquet' found in {out_dir}")
    seeds = np.random.SeedSequence(seed).spawn(len(sectors))
    run_parallel(sample_layer,
                 ((p, out_dir, prefix, n_samples, s) for p, s in zip(sectors, seeds)),
                 n_jobs)
