"""Refinement-program and older instrument text formats.

Readers: GSAS (FXYE, FXY, ESD, STD banks), .xye, FullProf free format
(start/step/stop line), Bruker UXD, Philips UDF and Sietronics CPI.
Writers: GSAS FXYE, .xye, FullProf free format and Bruker UXD.

Every reader returns ``(metadata, DataFrame)``. The DataFrame has ``2Theta``
(degrees) and ``Intensity`` columns, plus ``Sigma`` when the file stores
standard uncertainties. Anything that cannot be read with certainty (e.g.
time-of-flight GSAS banks) raises ``FormatError`` instead of giving a pattern
with a wrong axis.
"""

import re

import numpy as np
import pandas as pd

GSAS_EXTENSIONS = ("fxye", "gsas", "gsa", "gss", "gda", "xra")
EXTRA_EXTENSIONS = GSAS_EXTENSIONS + ("xye", "uxd", "udf", "cpi")
# Two-column extensions whose content may really be one of the formats above.
SNIFFED_EXTENSIONS = ("dat", "txt")


class FormatError(ValueError):
    """The file is not a supported variant of its format."""


def _frame(x, y, sigma=None):
    data = {'2Theta': np.asarray(x, dtype=float), 'Intensity': np.asarray(y, dtype=float)}
    if sigma is not None:
        data['Sigma'] = np.asarray(sigma, dtype=float)
    df = pd.DataFrame(data)
    if df.empty:
        raise FormatError("No data points found in the file.")
    return df


def _grid(start, step, n):
    return start + np.arange(n) * step


# ── Readers ──────────────────────────────────────────────────────────────
def _is_bank(line):
    return re.match(r'BANK\s+\d+\s+\d+\s+\d+', line) is not None


def parse_gsas(text):
    """First constant-wavelength bank of a GSAS powder file."""
    lines = text.splitlines()
    banks = [i for i, line in enumerate(lines) if _is_bank(line)]
    if not banks:
        raise FormatError("No BANK record found, so this is not a GSAS powder file.")
    fields = lines[banks[0]].split()
    n_points = int(fields[2])
    binning = fields[4].upper() if len(fields) > 4 else ''
    if not binning.startswith('CONS') or len(fields) < 7:
        raise FormatError(f"GSAS binning type '{binning or 'missing'}' is not supported: only "
                          "constant-step 2θ data (CONS) can be read, not time-of-flight or "
                          "energy-dispersive data.")
    # The record type is the last field; a bank without one is STD.
    kind = fields[-1].upper() if fields[-1][0].isalpha() and len(fields) > 7 else 'STD'
    start, step = float(fields[5]) / 100.0, float(fields[6]) / 100.0  # centidegrees

    body = []
    for line in lines[banks[0] + 1:]:
        if _is_bank(line):
            break
        if line.strip() and not line.startswith('#'):
            body.append(line)

    x, y, sigma = [], [], []
    if kind in ('FXYE', 'FXY'):
        width = len(kind) - 1
        for line in body[:n_points]:
            values = [float(v) for v in line.split()[:width]]
            x.append(values[0] / 100.0)
            y.append(values[1])
            if kind == 'FXYE':
                sigma.append(values[2])
    elif kind == 'ESD':  # 5 x (F8 intensity, F8 esd)
        for line in body:
            line = line.ljust(80)
            for i in range(0, 80, 16):
                if len(y) < n_points and line[i:i + 8].strip():
                    y.append(float(line[i:i + 8]))
                    sigma.append(float(line[i + 8:i + 16].strip() or 0))
    elif kind == 'STD':  # 10 x (I2 number of detectors, F6 intensity)
        for line in body:
            line = line.ljust(80)
            for i in range(0, 80, 8):
                if len(y) < n_points and line[i:i + 8].strip():
                    y.append(float(line[i + 2:i + 8].strip() or 0))
                    detectors = max(int(line[i:i + 2].strip() or 1), 1)
                    sigma.append(np.sqrt(max(y[-1], 0.0) / detectors))
    else:
        raise FormatError(f"GSAS record type '{kind}' is not supported "
                          "(supported: FXYE, FXY, ESD, STD).")
    if len(y) != n_points:
        raise FormatError(f"The BANK record announces {n_points} points, but {len(y)} were found.")

    metadata = {'Title': lines[0].strip(), 'Data Type': f'GSAS {kind}',
                'Number of Points': n_points}
    if len(banks) > 1:
        metadata['Note'] = f'File has {len(banks)} banks; only the first one was read'
    return metadata, _frame(x or _grid(start, step, n_points), y, sigma or None)


def parse_xye(text):
    """Three-column x, intensity, standard uncertainty file."""
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.DOTALL)
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line[0] in "#!'":
            continue
        try:
            rows.append([float(v) for v in re.split(r'[\s,;]+', line)[:3]])
        except ValueError:
            continue
    rows = [r for r in rows if len(r) >= 2]
    has_sigma = bool(rows) and all(len(r) == 3 for r in rows)
    df = _frame([r[0] for r in rows], [r[1] for r in rows],
                [r[2] for r in rows] if has_sigma else None)
    return {}, df.sort_values('2Theta', kind='stable').reset_index(drop=True)


def parse_fullprof(text):
    """FullProf free format: a 'start step stop' line, then intensities only.

    Accepted only if the number of intensities agrees with that line, so an
    ordinary multi-column table is never mistaken for this format.
    """
    lines = [l for l in text.splitlines() if l.strip() and l.lstrip()[0] not in "!#"]
    for i, line in enumerate(lines[:8]):
        try:
            start, step, stop = (float(v) for v in line.replace(',', ' ').split()[:3])
        except ValueError:
            continue
        if step <= 0 or stop <= start:
            continue
        n_points = int(round((stop - start) / step)) + 1
        try:
            y = [float(v) for l in lines[i + 1:] for v in l.replace(',', ' ').split()]
        except ValueError:
            continue
        if n_points > 10 and len(y) == n_points:
            return ({'Data Type': 'FullProf free format', 'Number of Points': n_points},
                    _frame(_grid(start, step, n_points), y))
    raise FormatError("No 'start step stop' line matching the number of intensities was found.")


def parse_uxd(text):
    """First range of a Bruker/Siemens UXD file."""
    header, values, mode, n_ranges = {}, [], None, 0
    for line in text.splitlines():
        line = line.split(';', 1)[0].strip()
        if not line:
            continue
        if line.startswith('_'):
            key, _, value = line[1:].partition('=')
            key = key.strip().upper()
            if key == 'DRIVE':
                n_ranges += 1
            if n_ranges > 1:
                continue
            if key in ('COUNTS', 'CPS', '2THETACOUNTS', '2THETACPS'):
                mode = key
            elif not value and mode is None:
                raise FormatError(f"UXD data section _{key} is not supported.")
            elif mode is None:
                header[key] = value.strip().strip("'").strip()
        elif n_ranges == 1 and mode:
            values.extend(float(v) for v in line.replace(',', ' ').split())
    if mode is None or not values:
        raise FormatError("No _COUNTS, _CPS, _2THETACOUNTS or _2THETACPS section was found.")

    if mode.startswith('2THETA'):
        if len(values) % 2:
            raise FormatError("The angle/intensity table of the UXD file is incomplete.")
        x, y = values[::2], values[1::2]
    else:
        if header.get('DRIVE', 'COUPLED').upper() not in ('COUPLED', '2THETA'):
            raise FormatError(f"The UXD scan axis '{header['DRIVE']}' is not 2θ.")
        if 'START' not in header or 'STEPSIZE' not in header:
            raise FormatError("The UXD file has no _START or _STEPSIZE value.")
        y = values
        x = _grid(float(header['START']), float(header['STEPSIZE']), len(y))

    names = {'SAMPLE': 'Sample Name', 'ANODE': 'X-ray Target', 'WL1': 'K-Alpha1 (Å)',
             'WL2': 'K-Alpha2 (Å)', 'WL3': 'K-Beta (Å)', 'KV': 'Voltage (kV)',
             'MA': 'Current (mA)', 'STEPTIME': 'Time per Step (s)',
             'DATEMEASURED': 'Date Measured'}
    metadata = {label: header[key] for key, label in names.items() if header.get(key)}
    metadata['Number of Points'] = len(y)
    if n_ranges > 1:
        metadata['Note'] = f'File has {n_ranges} ranges; only the first one was read'
    return metadata, _frame(x, y)


def parse_udf(text):
    """Philips/PANalytical UDF file."""
    head, found, body = text.partition('RawScan')
    if not found:
        raise FormatError("No RawScan section was found in the UDF file.")
    header = {}
    for line in head.splitlines():
        key, _, value = line.strip().rstrip('/').rstrip().rstrip(',').partition(',')
        header[key.strip()] = value.strip()
    try:
        start, stop = (float(v) for v in header['DataAngleRange'].split(',')[:2])
        step = float(header['ScanStepSize'])
    except (KeyError, ValueError):
        raise FormatError("The UDF header has no valid DataAngleRange or ScanStepSize.") from None
    y = [float(v) for v in body.split('/', 1)[0].replace(',', ' ').split()]
    if abs(start + (len(y) - 1) * step - stop) > 1.5 * step:
        raise FormatError("The number of intensities does not match the UDF angle range.")
    metadata = {'Number of Points': len(y)}
    for key, label in (('SampleIdent', 'Sample Name'), ('Anode', 'X-ray Target'),
                       ('GeneratorVoltage', 'Voltage (kV)'), ('TubeCurrent', 'Current (mA)'),
                       ('ScanStepTime', 'Time per Step (s)')):
        if header.get(key):
            metadata[label] = header[key]
    wavelengths = header.get('LabdaAlpha1'), header.get('LabdaAlpha2')
    for label, value in zip(('K-Alpha1 (Å)', 'K-Alpha2 (Å)'), wavelengths):
        if value:
            metadata[label] = value
    return metadata, _frame(_grid(start, step, len(y)), y)


def parse_cpi(text):
    """Sietronics CPI file."""
    lines = [line.strip() for line in text.splitlines()]
    if not lines or not lines[0].upper().startswith('SIETRONICS XRD SCAN'):
        raise FormatError("The file does not start with 'SIETRONICS XRD SCAN'.")
    if 'SCANDATA' not in lines:
        raise FormatError("No SCANDATA section was found in the CPI file.")
    start, stop, step = (float(v) for v in lines[1:4])
    y = [float(v) for line in lines[lines.index('SCANDATA') + 1:] for v in line.split()]
    if abs(start + (len(y) - 1) * step - stop) > 1.5 * step:
        raise FormatError("The number of intensities does not match the CPI angle range.")
    metadata = {'X-ray Target': lines[4], 'K-Alpha1 (Å)': lines[5], 'Number of Points': len(y)}
    return metadata, _frame(_grid(start, step, len(y)), y)


def parse_extra(extension, text):
    """Read ``text`` if it is one of the formats of this module.

    Returns ``(metadata, DataFrame)``, or ``None`` for a .dat/.txt file that is
    a plain table. Raises ``FormatError`` if the file cannot be read.
    """
    extension = extension.lower()
    text = text.lstrip('\ufeff')
    try:
        if extension in GSAS_EXTENSIONS:
            return parse_gsas(text)
        if extension in ('xye', 'uxd', 'udf', 'cpi'):
            return {'xye': parse_xye, 'uxd': parse_uxd,
                    'udf': parse_udf, 'cpi': parse_cpi}[extension](text)
        if extension in SNIFFED_EXTENSIONS:
            if any(_is_bank(line) for line in text.splitlines()[:50]):
                return parse_gsas(text)
            try:
                return parse_fullprof(text)
            except FormatError:
                return None
        return None
    except FormatError:
        raise
    except (ValueError, IndexError) as exc:
        raise FormatError(f"The .{extension} file is damaged or of an unknown variant ({exc}).") from exc


# ── Writers ──────────────────────────────────────────────────────────────
def _ascii(text, length=60):
    """One printable-ASCII line: the target programs do not expect Unicode."""
    return re.sub(r'[^\x20-\x7e]', '_', str(text))[:length].strip() or 'XRD data'


def sigma_values(df):
    """Uncertainties stored in the file, otherwise sqrt(I) (counting statistics).

    Zero or negative intensities get the uncertainty of the smallest positive
    one, because a zero uncertainty means an infinite weight in a refinement.
    """
    y = df['Intensity'].to_numpy(dtype=float)
    positive = y[y > 0]
    floor = positive.min() if positive.size else 1.0
    estimate = np.sqrt(np.maximum(y, floor))
    if 'Sigma' not in df:
        return estimate
    sigma = df['Sigma'].to_numpy(dtype=float)
    return np.where(np.isfinite(sigma) & (sigma > 0), sigma, estimate)


def write_xye(df):
    return ''.join(f"{x:.6f} {y:.8g} {s:.8g}\n" for x, y, s in
                   zip(df['2Theta'], df['Intensity'], sigma_values(df)))


def write_fxye(df, title):
    """GSAS FXYE file: 80-character records, angles in centidegrees."""
    x = df['2Theta'].to_numpy(dtype=float) * 100.0
    step = (x[-1] - x[0]) / (len(x) - 1)
    records = [_ascii(title),
               f"BANK 1 {len(x)} {len(x)} CONS {x[0]:.4f} {step:.6f} 0 0 FXYE"]
    records += [f"{a:15.6f} {b:15.8g} {c:15.8g}" for a, b, c in
                zip(x, df['Intensity'], sigma_values(df))]
    return ''.join(record.ljust(80) + '\r\n' for record in records)


def write_fullprof(df, title):
    """FullProf free format (Ins = 0): start, step, stop, then 10 values a line."""
    x = df['2Theta'].to_numpy(dtype=float)
    step = (x[-1] - x[0]) / (len(x) - 1)
    values = [f"{v:.8g}" for v in df['Intensity']]
    lines = [f"{x[0]:.6f} {step:.8f} {x[-1]:.6f} {_ascii(title)}"]
    lines += [' '.join(values[i:i + 10]) for i in range(0, len(values), 10)]
    return '\n'.join(lines) + '\n'


def write_uxd(metadata, df, title):
    """Bruker UXD file with one coupled range and explicit angles."""
    x = df['2Theta'].to_numpy(dtype=float)
    step = (x[-1] - x[0]) / (len(x) - 1)

    def number(key, default):
        match = re.match(r'\s*\d*\.?\d+', str(metadata.get(key, '')))
        return float(match.group()) if match else default

    anode = _ascii(metadata.get('X-ray Target', 'Cu')).replace("'", '')
    sample = _ascii(title).replace("'", '')
    lines = [
        "; Converted with XRDlicious",
        "_FILEVERSION=2",
        f"_SAMPLE='{sample}'",
        "_WL_UNIT='A'",
        f"_WL1={number('K-Alpha1 (Å)', 1.540598):.6f}",
        f"_WL2={number('K-Alpha2 (Å)', 1.544426):.6f}",
        f"_WL3={number('K-Beta (Å)', 1.392250):.6f}",
        "_WLRATIO=0.500000",
        f"_ANODE='{anode}'",
        "; (Data for Range number 1)",
        "_DRIVE='COUPLED'",
        f"_STEPTIME={number('Time per Step (s)', 1.0):.6f}",
        f"_STEPSIZE={step:.6f}",
        "_STEPMODE='C'",
        f"_START={x[0]:.6f}",
        f"_THETA={x[0] / 2:.6f}",
        f"_2THETA={x[0]:.6f}",
        f"_KV={number('Voltage (kV)', 40):g}",
        f"_MA={number('Current (mA)', 40):g}",
        "_2THETACOUNTS",
    ]
    lines += [f"{a:.6f}\t{b:.8g}" for a, b in zip(x, df['Intensity'])]
    return '\n'.join(lines) + '\n'
