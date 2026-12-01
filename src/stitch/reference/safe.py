"""Source-group exclusion, Gaia-anchored residual, and reference-bank utilities."""
import joblib
import numpy as np
import pandas as pd

from ._spatial_math import reference_features
from ._cnf_math import spatial_features


def validate_disjoint(reference, query):
    for column in ['tic_id', 'physical_group_id']:
        if column not in reference or column not in query:
            raise ValueError(f'Reference and query require {column}')
        if reference[column].isna().any() or query[column].isna().any():
            raise ValueError(f'Missing source identity: {column}')
        if set(reference[column].astype(str)) & set(query[column].astype(str)):
            raise ValueError(f'Reference bank contains a query {column}')
    if 'role' in reference and not reference.role.eq('train').all():
        raise ValueError('Only training labels may enter reference features')
    if not reference.systematic_score.gt(.95).all():
        raise ValueError('Reference sectors must individually pass TARS >0.95')


def validate_reference_bank(bank, cohort):
    if not bank.source_row.is_unique or not cohort.source_row.is_unique:
        raise ValueError('Duplicate source rows in reference provenance')
    joined = bank.merge(cohort, on='source_row', suffixes=('', '_cohort'), how='left', validate='one_to_one')
    if not joined.role.eq('train').all() or not joined.fit_row.eq(True).all():
        raise ValueError('Reference bank contains non-fitting or non-training rows')
    if not joined.systematic_score.gt(.95).all():
        raise ValueError('Reference bank contains unqualified sectors')
    for name in ['tic_id', 'physical_group_id', 'reference_fold', 'sector']:
        if not joined[name].astype(str).eq(joined[name + '_cohort'].astype(str)).all():
            raise ValueError(f'Reference provenance mismatch: {name}')
    forbidden = set(cohort.loc[~cohort.role.eq('train'), 'physical_group_id'].astype(str))
    if forbidden & set(bank.physical_group_id.astype(str)):
        raise ValueError('Reference bank overlaps validation/test physical groups')


def check_new_identity(root, cohort, tic, target):
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if str(target['disposition']) in ['DUPLICATE', 'ARTIFACT']:
        raise ValueError('Target catalog marks this source as duplicate/artifact')
    catalog = pd.read_parquet(root / 'identity_catalog.parquet', columns=['ID', 'GAIA', 'ra', 'dec'])
    separation = SkyCoord(catalog.ra.to_numpy() * u.deg, catalog.dec.to_numpy() * u.deg).separation(
        SkyCoord(float(target['ra']) * u.deg, float(target['dec']) * u.deg)
    ).arcsec
    gaia = str(target['GAIA'])
    collision = catalog.ID.astype(str).eq(str(tic)).to_numpy() | (separation < 2)
    if gaia not in ['', '--', 'nan', 'None']:
        collision |= catalog.GAIA.astype(str).eq(gaia).to_numpy()
    if np.any(collision) or int(tic) in set(cohort.tic_id):
        raise ValueError(f'TIC {tic} overlaps the historical physical-source cohort; use saved historical predictions')
    return dict(
        tic_id=int(tic), gaia_id=gaia, cohort_collision=False,
        nearest_cohort_arcsec=float(np.nanmin(separation)),
        policy='Same TIC, Gaia or <2 arcsec; reject all cohort matches before frozen color application',
    )


def spatial_bank_features(reference, query):
    validate_disjoint(reference, query)
    return reference_features(reference, query)


def cnf_features(reference, query):
    validate_disjoint(reference, query)
    return spatial_features(reference, query)


def attach_spatial_references(root, bank, cohort, frame, tic):
    from ..features import context as rebuild
    from ..features.context import color_design
    if int(tic) in set(cohort.tic_id):
        raise ValueError('New-source preparation cannot use a historical cohort TIC')
    fold = rebuild.hash_bucket(str(tic), 5, 'reference')
    groups = set(frame.physical_group_id.astype(str))
    ref = bank[
        bank.reference_fold.ne(fold)
        & ~bank.tic_id.eq(int(tic))
        & ~bank.physical_group_id.astype(str).isin(groups)
    ]
    f = frame.drop(columns=rebuild.REFCOLS, errors='ignore').reset_index(drop=True).copy()
    f = pd.concat([f, spatial_bank_features(ref, f)], axis=1)
    f['reference_fold'] = fold
    good = np.isfinite(f.gaiarp) & np.isfinite(f.bp_rp)
    f['has_gaia_anchor'] = good
    f['gaia_log_anchor'] = 0.0
    color = joblib.load(root / f'color_fold_{fold}.pkl')
    if good.any():
        f.loc[good, 'gaia_log_anchor'] = (
            -0.4 * np.log(10) * (f.loc[good, 'gaiarp'] - 10)
            + color.predict(color_design(f.loc[good, 'bp_rp']))
        )
    f['missing_anchor_fallback'] = ~good
    return f


def residual(frame, total, target='gaia_rp', prior='pred_knn'):
    from ..features.context import group_median
    value = np.log(frame.sector_median.to_numpy() / frame[prior].to_numpy()) - total
    if target == 'relative':
        return value - group_median(value, frame.tic_id.to_numpy())
    if target != 'gaia_rp':
        raise ValueError('Unknown target')
    value -= frame.gaia_log_anchor.to_numpy()
    missing = ~frame.has_gaia_anchor.to_numpy()
    if missing.any():
        value[missing] -= group_median(value[missing], frame.tic_id.to_numpy()[missing])
    return value
