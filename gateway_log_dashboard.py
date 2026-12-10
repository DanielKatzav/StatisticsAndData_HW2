"""Build a self-contained interactive HTML explorer for the gateway logs."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
LOG_FILES = {
    "gateway_log_1.csv": "Log 1",
    "gateway_log_2.csv": "Log 2",
    "gateway_log_3.csv": "Log 3",
    "gateway_log_clean.csv": "Clean log",
}
FIELDS = ("timestamp", "server", "client", "gateway", "gw_version", "bytes", "latency_ms")


def number_or_none(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def fix_server_names(df: pd.DataFrame):
    df['server'] = df['server'].str.strip().str.lower()
    return df


def drop_synthetic_requests(df: pd.DataFrame):
    allowed_clients = ['ios', 'android', 'web', 'partner']
    df = df.loc[df['client'].isin(allowed_clients)]

    # Filter out non-positive values for bytes received
    df = df[df['bytes'] > 0]

    return df


def change_request_ids_for_numbers_only(df: pd.DataFrame):
    df['request_num'] = df['request_id'].str.extract(r'(\d+)').astype(int)
    return df


def remove_fractional_bytes_requests(df: pd.DataFrame):
    df = df[df['bytes'] == df['bytes'].round()]
    return df


def find_recording_problem_of_latency_by_gw_version(df: pd.DataFrame):
    tolerance_db = 0.15
    server_median_across_all_versions = df.groupby('server')['latency_ms'].median()

    # Get medians of each server with the specific gw_version into a table
    median_table = df.groupby(['server', 'gw_version'])['latency_ms'].median().unstack()

    for version in median_table.columns:
        version_median_across_all_servers = median_table[version]

        # Guaranteed to be median > 0 since there are no 0 latency in the tables, hence, median is strictly bigger than 0
        version_ratio_per_server = server_median_across_all_versions / version_median_across_all_servers

        # Latency distributes as lognorm, so log of latency distributes normal.
        log_ratio = np.log10(version_ratio_per_server)

        log_ratio = log_ratio.dropna()

        factor = np.round(log_ratio.median())
        if (abs(log_ratio - factor) < tolerance_db).all():
            is_this_version = df['gw_version'] == version
            df.loc[is_this_version, 'latency_ms'] *= 10 ** factor

    return df


def handle_fractional_bytes_rows(df: pd.DataFrame):
    latency_cap_in_ms = 2500

    fractional_mask = df['bytes'] != df['bytes'].round()
    fraction_bytes_df = df.loc[fractional_mask, ['bytes', 'latency_ms']].copy()

    print("Before handling fractional-byte rows:")
    print(fraction_bytes_df.head())

    if fraction_bytes_df.empty:
        return df

    latency_impossible = df['latency_ms'] > latency_cap_in_ms
    bytes_fits_latency = df['bytes'] <= latency_cap_in_ms
    is_swapped = latency_impossible & bytes_fits_latency
    is_unrecoverable = latency_impossible & ~bytes_fits_latency

    df.loc[is_swapped, ['bytes', 'latency_ms']] = df.loc[is_swapped, ['latency_ms', 'bytes']].to_numpy()
    return df[~is_unrecoverable]


def clean_log_data(raw_df):
    """Return the dataframe that the dashboard should display.

    Add your cleaning and preprocessing steps in the marked section below.
    This currently makes a copy and passes the data through unchanged.
    """
    processed_df = raw_df.dropna(subset=['latency_ms', 'bytes', 'server', 'gw_version'])
    processed_df = processed_df[processed_df['latency_ms'] > 0]
    for text_column in ['server', 'gateway', 'gw_version', 'client']:
        processed_df[text_column] = processed_df[text_column].str.strip().str.lower()
    processed_df = processed_df.drop_duplicates(subset='request_id')

    processed_df = fix_server_names(processed_df)
    processed_df = drop_synthetic_requests(processed_df)
    processed_df = change_request_ids_for_numbers_only(processed_df)
    processed_df = handle_fractional_bytes_rows(processed_df)
    processed_df = find_recording_problem_of_latency_by_gw_version(processed_df)

    return processed_df


def json_safe_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat(sep=" ")
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def read_logs():
    result = {}
    for filename, label in LOG_FILES.items():
        path = HERE / filename
        raw_df = pd.read_csv(path, dtype={"gw_version": str})
        processed_df = clean_log_data(raw_df)

        missing_fields = set(FIELDS) - set(processed_df.columns)
        if missing_fields:
            raise ValueError(
                f"{filename} is missing dashboard columns after cleaning: "
                f"{', '.join(sorted(missing_fields))}"
            )

        rows = []
        for source_row in processed_df.loc[:, FIELDS].to_dict(orient="records"):
            row = {
                field: (
                    number_or_none(source_row[field])
                    if field in {"bytes", "latency_ms"}
                    else json_safe_value(source_row[field])
                )
                for field in FIELDS
            }
            rows.append(row)
        result[filename] = {"label": label, "rows": rows}
    return result


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gateway Log Explorer</title>
<style>
:root { color-scheme: light; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #18212f; background: #f5f7fa; }
body { margin: 0; padding: 28px; }
main { max-width: 1280px; margin: auto; }
h1 { margin: 0 0 6px; font-size: 1.8rem; }
.subtitle, .note { color: #566477; margin: 0 0 20px; }
.filters { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin: 20px 0; }
label { display: grid; gap: 6px; font-size: .9rem; font-weight: 600; }
select, button { font: inherit; padding: 9px 10px; border: 1px solid #bdc8d6; border-radius: 6px; background: white; color: inherit; }
button { cursor: pointer; align-self: end; }
.summary { margin: 16px 0; font-weight: 600; }
.table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; background: white; }
th, td { text-align: right; padding: 9px 11px; border-bottom: 1px solid #e1e6ed; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead { background: #eef2f7; }
.charts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 480px), 1fr)); gap: 22px; margin-top: 28px; }
.chart-section { min-width: 0; }
.chart-header { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }
h2 { font-size: 1.1rem; margin: 0; }
.chart { width: 100%; min-height: 310px; }
svg { display: block; width: 100%; height: 310px; overflow: visible; }
.gridline { stroke: #dce3eb; stroke-width: 1; }
.axis { stroke: #8290a2; stroke-width: 1; }
.bar { fill: #4578a8; }
.line { fill: none; stroke: #4578a8; stroke-width: 2.5; }
.point { fill: #4578a8; }
.tick { fill: #5d6878; font-size: 11px; }
.axis-label { fill: #39465a; font-size: 12px; }
.empty { color: #667085; padding: 40px 10px; text-align: center; }
.toggle { display: flex; align-items: center; gap: 7px; font-size: .9rem; font-weight: 400; }
@media (max-width: 600px) { body { padding: 16px; } th, td { padding: 7px; } }
</style>
</head>
<body>
<main>
  <h1>Gateway Log Explorer</h1>
  <p class="subtitle">Filter the logs and inspect descriptive statistics and request patterns.</p>
  <p class="note">Category values are shown as recorded, including capitalization and whitespace differences.</p>
  <section class="filters" aria-label="Log filters">
    <label>Dataset<select id="dataset"></select></label>
    <label>Server<select id="server"></select></label>
    <label>Client<select id="client"></select></label>
    <label>Gateway version<select id="gw_version"></select></label>
    <label>Gateway<select id="gateway"></select></label>
    <button id="clear" type="button">Clear filters</button>
  </section>
  <p id="summary" class="summary" aria-live="polite"></p>
  <div class="table-wrap">
    <table aria-label="Descriptive statistics for filtered rows">
      <thead><tr><th>Measure</th><th>Count</th><th>Mean</th><th>Std</th><th>Min</th><th>25%</th><th>Median</th><th>75%</th><th>Max</th></tr></thead>
      <tbody id="describe"></tbody>
    </table>
  </div>
  <section aria-label="High-latency request summary">
    <h2>Requests above 2,500 ms</h2>
    <p id="threshold-summary" class="summary" aria-live="polite"></p>
    <div class="table-wrap">
      <table aria-label="Descriptive statistics for requests above 2500 milliseconds">
        <thead><tr><th>Measure</th><th>Count</th><th>Mean</th><th>Std</th><th>Min</th><th>25%</th><th>Median</th><th>75%</th><th>Max</th></tr></thead>
        <tbody id="threshold-describe"></tbody>
      </table>
    </div>
  </section>
  <section class="charts">
    <div class="chart-section">
      <div class="chart-header">
        <h2 id="hist-title">Distribution</h2>
        <label>Measure<select id="measure"><option value="latency_ms">Latency (ms)</option><option value="bytes">Response size (bytes)</option></select></label>
        <label class="toggle"><input id="log-scale" type="checkbox"> Log scale</label>
      </div>
      <div id="histogram" class="chart" role="img" aria-label="Histogram for the selected measure"></div>
    </div>
    <div class="chart-section">
      <div class="chart-header"><h2>Hourly median latency</h2></div>
      <div id="timeline" class="chart" role="img" aria-label="Hourly median latency over time"></div>
    </div>
    <div class="chart-section">
      <div class="chart-header">
        <h2>Requests per time frame</h2>
        <label>Time frame<select id="bucket-size">
          <option value="900000">15 minutes</option>
          <option value="3600000" selected>1 hour</option>
          <option value="21600000">6 hours</option>
        </select></label>
      </div>
      <div id="request-count" class="chart" role="img" aria-label="Request count per selected time frame"></div>
    </div>
    <div class="chart-section">
      <div class="chart-header"><h2>Peak in-flight requests per time frame</h2></div>
      <p class="note">Estimated from each request's arrival time and latency. The same time-frame selector applies.</p>
      <div id="in-flight" class="chart" role="img" aria-label="Peak number of in-flight requests per selected time frame"></div>
    </div>
    <div class="chart-section">
      <div class="chart-header"><h2>Hourly median time between requests</h2></div>
      <p class="note">Gaps are between consecutive filtered requests and are assigned to the hour when the later request arrived.</p>
      <div id="interarrival" class="chart" role="img" aria-label="Hourly median time between selected requests"></div>
    </div>
    <div class="chart-section">
      <div class="chart-header"><h2>Hourly median completion-to-next-arrival gap</h2></div>
      <p class="note">Negative means the next selected request arrived before the previous selected request completed; overlap alone does not prove backpressure.</p>
      <div id="completion-gap" class="chart" role="img" aria-label="Hourly median signed gap from request completion to next arrival"></div>
    </div>
  </section>
</main>
<script id="embedded-data" type="application/json">__DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("embedded-data").textContent);
const dimensionIds = ["server", "client", "gw_version", "gateway"];
const ALL = "__all__";
const datasetSelect = document.getElementById("dataset");
const fmt = value => value == null || !Number.isFinite(value) ? "—" : Number(value).toLocaleString("en-US", {maximumFractionDigits: 2});

for (const [filename, entry] of Object.entries(DATA)) {
  const option = document.createElement("option");
  option.value = filename;
  option.textContent = entry.label;
  datasetSelect.appendChild(option);
}

function currentRows() { return DATA[datasetSelect.value].rows; }
function selected(id) { return document.getElementById(id).value; }
function matchingRows(exclude) {
  return currentRows().filter(row => dimensionIds.every(id => id === exclude || selected(id) === ALL || row[id] === selected(id)));
}
function setOptions(id, values, oldValue) {
  const select = document.getElementById(id);
  select.replaceChildren();
  const allOption = document.createElement("option");
  allOption.value = ALL;
  allOption.textContent = "All";
  select.appendChild(allOption);
  for (const value of values) {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = JSON.stringify(value);
    select.appendChild(option);
  }
  select.value = values.includes(oldValue) ? oldValue : ALL;
}
function updateOptions() {
  for (const id of dimensionIds) {
    const oldValue = selected(id);
    const values = [...new Set(matchingRows(id).map(row => row[id]).filter(value => value !== null && value !== ""))].sort((a, b) => String(a).localeCompare(String(b)));
    setOptions(id, values, oldValue);
  }
}
function quantile(sorted, p) {
  if (!sorted.length) return null;
  const position = (sorted.length - 1) * p;
  const lower = Math.floor(position);
  const fraction = position - lower;
  return sorted[lower] + (sorted[Math.min(lower + 1, sorted.length - 1)] - sorted[lower]) * fraction;
}
function stats(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!sorted.length) return [0, null, null, null, null, null, null, null];
  const mean = sorted.reduce((sum, value) => sum + value, 0) / sorted.length;
  const variance = sorted.length > 1 ? sorted.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (sorted.length - 1) : null;
  return [sorted.length, mean, variance == null ? null : Math.sqrt(variance), sorted[0], quantile(sorted, .25), quantile(sorted, .5), quantile(sorted, .75), sorted[sorted.length - 1]];
}
function renderDescribe(rows, targetId="describe") {
  const body = document.getElementById(targetId);
  body.replaceChildren();
  for (const [field, label] of [["bytes", "Response size (bytes)"], ["latency_ms", "Latency (ms)"]]) {
    const tr = document.createElement("tr");
    const cells = [label, ...stats(rows.map(row => row[field]))];
    cells.forEach((value, index) => {
      const td = document.createElement("td");
      td.textContent = index === 0 ? value : fmt(value);
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
}
function renderThresholdAnalysis(rows) {
  const threshold = 2500;
  const above = rows.filter(row => Number.isFinite(row.latency_ms) && row.latency_ms > threshold);
  const fractionalBytes = above.filter(row => Number.isFinite(row.bytes) && Math.abs(row.bytes - Math.round(row.bytes)) > 1e-9);
  const share = above.length ? 100 * fractionalBytes.length / above.length : 0;
  document.getElementById("threshold-summary").textContent =
    above.length.toLocaleString() + " requests exceed 2,500 ms; " +
    fractionalBytes.length.toLocaleString() + " of them have a fractional response-byte value (" + fmt(share) + "%).";
  renderDescribe(above, "threshold-describe");
}
function svgShell(width, height, content) {
  return '<svg viewBox="0 0 ' + width + ' ' + height + '" role="img">' + content + '</svg>';
}
function renderHistogram(rows) {
  const field = selected("measure");
  const label = field === "latency_ms" ? "Latency (ms)" : "Response size (bytes)";
  document.getElementById("hist-title").textContent = label + " distribution";
  let values = rows.map(row => row[field]).filter(Number.isFinite);
  const target = document.getElementById("histogram");
  if (!values.length) { target.innerHTML = '<div class="empty">No numeric data for these filters.</div>'; return; }
  const useLog = document.getElementById("log-scale").checked;
  const transform = value => useLog ? Math.log10(value + 1) : value;
  const inverse = value => useLog ? Math.pow(10, value) - 1 : value;
  const plotted = values.map(transform);
  let min = Math.min(...plotted), max = Math.max(...plotted);
  if (min === max) { min -= .5; max += .5; }
  const width = 760, height = 310, left = 62, right = 20, top = 18, bottom = 52;
  const plotW = width - left - right, plotH = height - top - bottom, binCount = 24;
  const bins = Array(binCount).fill(0);
  for (const value of plotted) bins[Math.min(binCount - 1, Math.floor((value - min) / (max - min) * binCount))]++;
  const maxCount = Math.max(...bins, 1);
  let content = '';
  for (let i = 0; i <= 4; i++) {
    const y = top + plotH - plotH * i / 4;
    const count = Math.round(maxCount * i / 4);
    content += '<line class="gridline" x1="' + left + '" y1="' + y + '" x2="' + (width-right) + '" y2="' + y + '"></line>';
    content += '<text class="tick" text-anchor="end" x="' + (left-8) + '" y="' + (y+4) + '">' + count + '</text>';
  }
  const barW = plotW / binCount;
  bins.forEach((count, i) => {
    const h = count / maxCount * plotH, x = left + i * barW, y = top + plotH - h;
    const low = inverse(min + (max-min) * i / binCount), high = inverse(min + (max-min) * (i+1) / binCount);
    content += '<rect class="bar" x="' + (x+1) + '" y="' + y + '" width="' + Math.max(1,barW-2) + '" height="' + h + '"><title>' + fmt(low) + ' to ' + fmt(high) + ': ' + count + ' rows</title></rect>';
  });
  for (let i = 0; i <= 4; i++) {
    const x = left + plotW * i / 4;
    content += '<line class="axis" x1="' + x + '" y1="' + (top+plotH) + '" x2="' + x + '" y2="' + (top+plotH+5) + '"></line>';
    content += '<text class="tick" text-anchor="middle" x="' + x + '" y="' + (height-26) + '">' + fmt(inverse(min + (max-min)*i/4)) + '</text>';
  }
  content += '<line class="axis" x1="' + left + '" y1="' + top + '" x2="' + left + '" y2="' + (top+plotH) + '"></line>';
  content += '<line class="axis" x1="' + left + '" y1="' + (top+plotH) + '" x2="' + (width-right) + '" y2="' + (top+plotH) + '"></line>';
  content += '<text class="axis-label" text-anchor="middle" x="' + (left+plotW/2) + '" y="' + (height-5) + '">' + label + (useLog ? ' (log scale)' : '') + '</text>';
  content += '<text class="axis-label" text-anchor="middle" transform="translate(15 ' + (top+plotH/2) + ') rotate(-90)">Rows</text>';
  target.innerHTML = svgShell(width, height, content);
}
function timestampMillis(row) {
  let value = String(row.timestamp).replace(" ", "T");
  if (!/(Z|[+-]\d{2}:?\d{2})$/.test(value)) value += "Z";
  return Date.parse(value);
}
function renderSeries(targetId, points, yLabel, zeroLine=false) {
  const target = document.getElementById(targetId);
  if (!points.length) { target.innerHTML = '<div class="empty">No data for these filters.</div>'; return; }
  const width = 760, height = 310, left = 62, right = 22, top = 18, bottom = 54;
  const plotW = width-left-right, plotH = height-top-bottom;
  let minY = Math.min(...points.map(point => point.value)), maxY = Math.max(...points.map(point => point.value));
  if (zeroLine) { minY = Math.min(minY, 0); maxY = Math.max(maxY, 0); }
  if (minY === maxY) { minY -= 1; maxY += 1; }
  const minX = points[0].time, maxX = points[points.length-1].time;
  const xAt = time => left + (maxX === minX ? plotW/2 : (time-minX)/(maxX-minX)*plotW);
  const yAt = value => top + plotH - (value-minY)/(maxY-minY)*plotH;
  let content = '';
  for (let i=0; i<=4; i++) {
    const y = top + plotH - plotH*i/4, value = minY + (maxY-minY)*i/4;
    content += '<line class="gridline" x1="' + left + '" y1="' + y + '" x2="' + (width-right) + '" y2="' + y + '"></line>';
    content += '<text class="tick" text-anchor="end" x="' + (left-8) + '" y="' + (y+4) + '">' + fmt(value) + '</text>';
  }
  if (zeroLine && minY < 0 && maxY > 0) {
    const yZero = yAt(0);
    content += '<line class="axis" x1="' + left + '" y1="' + yZero + '" x2="' + (width-right) + '" y2="' + yZero + '"></line>';
  }
  const path = points.map((point, i) => (i ? 'L' : 'M') + xAt(point.time) + ' ' + yAt(point.value)).join(' ');
  content += '<path class="line" d="' + path + '"></path>';
  for (const point of points) {
    const x = xAt(point.time), y = yAt(point.value), date = new Date(point.time).toISOString().slice(0,16).replace("T", " ");
    content += '<circle class="point" cx="' + x + '" cy="' + y + '" r="3"><title>' + date + ' UTC — ' + point.detail + '</title></circle>';
  }
  for (let i=0; i<=4; i++) {
    const time = minX + (maxX-minX)*i/4, x = xAt(time), label = new Date(time).toISOString().slice(5,16).replace("T", " ");
    content += '<text class="tick" text-anchor="middle" x="' + x + '" y="' + (height-27) + '">' + label + '</text>';
  }
  content += '<line class="axis" x1="' + left + '" y1="' + top + '" x2="' + left + '" y2="' + (top+plotH) + '"></line>';
  content += '<line class="axis" x1="' + left + '" y1="' + (top+plotH) + '" x2="' + (width-right) + '" y2="' + (top+plotH) + '"></line>';
  content += '<text class="axis-label" text-anchor="middle" x="' + (left+plotW/2) + '" y="' + (height-5) + '">Time (UTC)</text>';
  content += '<text class="axis-label" text-anchor="middle" transform="translate(15 ' + (top+plotH/2) + ') rotate(-90)">' + yLabel + '</text>';
  target.innerHTML = svgShell(width, height, content);
}
function hourlyMedian(valuesByHour, unit, detailLabel) {
  return [...valuesByHour.entries()].sort((a,b)=>a[0]-b[0]).map(([time, values]) => {
    values.sort((a,b)=>a-b);
    const value = quantile(values, .5);
    return {time, value, detail: 'median ' + fmt(value) + ' ' + unit + '; n=' + values.length + ' ' + detailLabel};
  });
}
function renderTimeline(rows) {
  const buckets = new Map();
  for (const row of rows) {
    const time = timestampMillis(row);
    if (!Number.isFinite(time) || !Number.isFinite(row.latency_ms)) continue;
    const hour = Math.floor(time / 3600000) * 3600000;
    if (!buckets.has(hour)) buckets.set(hour, []);
    buckets.get(hour).push(row.latency_ms);
  }
  renderSeries("timeline", hourlyMedian(buckets, "ms", "requests"), "Median latency (ms)");
}
function renderBucketBars(targetId, points, yLabel, itemLabel) {
  const target = document.getElementById(targetId);
  if (!points.length) { target.innerHTML = '<div class="empty">No data for these filters.</div>'; return; }
  const width = 760, height = 310, left = 62, right = 22, top = 18, bottom = 54;
  const plotW = width-left-right, plotH = height-top-bottom;
  const maxY = Math.max(1, ...points.map(point => point.value));
  const barW = plotW / points.length;
  let content = '';
  for (let i=0; i<=4; i++) {
    const y = top + plotH - plotH*i/4, value = maxY*i/4;
    content += '<line class="gridline" x1="' + left + '" y1="' + y + '" x2="' + (width-right) + '" y2="' + y + '"></line>';
    content += '<text class="tick" text-anchor="end" x="' + (left-8) + '" y="' + (y+4) + '">' + fmt(value) + '</text>';
  }
  points.forEach((point, i) => {
    const h = point.value / maxY * plotH, x = left + i*barW, y = top + plotH - h;
    content += '<rect class="bar" x="' + (x+1) + '" y="' + y + '" width="' + Math.max(1,barW-2) + '" height="' + h + '"><title>' + new Date(point.time).toISOString().slice(0,16).replace("T", " ") + ' UTC: ' + point.value + ' ' + itemLabel + '</title></rect>';
  });
  for (let i=0; i<=4; i++) {
    const index = Math.min(points.length-1, Math.round((points.length-1)*i/4));
    const x = left + (index+.5)*barW;
    const label = new Date(points[index].time).toISOString().slice(5,16).replace("T", " ");
    content += '<text class="tick" text-anchor="middle" x="' + x + '" y="' + (height-27) + '">' + label + '</text>';
  }
  content += '<line class="axis" x1="' + left + '" y1="' + top + '" x2="' + left + '" y2="' + (top+plotH) + '"></line>';
  content += '<line class="axis" x1="' + left + '" y1="' + (top+plotH) + '" x2="' + (width-right) + '" y2="' + (top+plotH) + '"></line>';
  content += '<text class="axis-label" text-anchor="middle" x="' + (left+plotW/2) + '" y="' + (height-5) + '">Time (UTC)</text>';
  content += '<text class="axis-label" text-anchor="middle" transform="translate(15 ' + (top+plotH/2) + ') rotate(-90)">' + yLabel + '</text>';
  target.innerHTML = svgShell(width, height, content);
}
function bucketRange(startTime, endTime, bucketMs) {
  const first = Math.floor(startTime / bucketMs) * bucketMs;
  const last = Math.floor(endTime / bucketMs) * bucketMs;
  const result = [];
  for (let time=first; time<=last; time+=bucketMs) result.push(time);
  return result;
}
function renderRequestCount(rows) {
  const bucketMs = Number(document.getElementById("bucket-size").value);
  const times = rows.map(timestampMillis).filter(Number.isFinite);
  if (!times.length) { renderBucketBars("request-count", [], "Requests", "requests"); return; }
  const counts = new Map();
  for (const time of times) {
    const bucket = Math.floor(time / bucketMs) * bucketMs;
    counts.set(bucket, (counts.get(bucket) || 0) + 1);
  }
  const points = bucketRange(Math.min(...times), Math.max(...times), bucketMs)
    .map(time => ({time, value: counts.get(time) || 0}));
  renderBucketBars("request-count", points, "Requests", "requests");
}
function renderInFlight(rows) {
  const bucketMs = Number(document.getElementById("bucket-size").value);
  const events = new Map();
  const arrivals = [];
  let lastCompletion = -Infinity;
  for (const row of rows) {
    const start = timestampMillis(row);
    const latency = Number(row.latency_ms);
    if (!Number.isFinite(start) || !Number.isFinite(latency) || latency < 0) continue;
    const end = start + latency;
    events.set(start, (events.get(start) || 0) + 1);
    events.set(end, (events.get(end) || 0) - 1);
    arrivals.push(start);
    lastCompletion = Math.max(lastCompletion, end);
  }
  if (!arrivals.length) { renderBucketBars("in-flight", [], "In-flight requests", "in-flight requests"); return; }
  const peaks = new Map();
  let active = 0;
  let previousTime = null;
  for (const [time, delta] of [...events.entries()].sort((a,b)=>a[0]-b[0])) {
    if (active > 0 && previousTime !== null && time > previousTime) {
      let cursor = previousTime;
      while (cursor < time) {
        const bucket = Math.floor(cursor / bucketMs) * bucketMs;
        peaks.set(bucket, Math.max(peaks.get(bucket) || 0, active));
        cursor = Math.min(time, bucket + bucketMs);
      }
    }
    active += delta;
    previousTime = time;
  }
  const points = bucketRange(Math.min(...arrivals), lastCompletion, bucketMs)
    .map(time => ({time, value: peaks.get(time) || 0}));
  renderBucketBars("in-flight", points, "Peak concurrent requests", "in-flight requests");
}
function renderInterarrival(rows) {
  const ordered = rows.map(row => ({time: timestampMillis(row)})).filter(item => Number.isFinite(item.time)).sort((a,b)=>a.time-b.time);
  const buckets = new Map();
  for (let i=1; i<ordered.length; i++) {
    const later = ordered[i].time;
    const hour = Math.floor(later / 3600000) * 3600000;
    if (!buckets.has(hour)) buckets.set(hour, []);
    buckets.get(hour).push((later - ordered[i-1].time) / 1000);
  }
  renderSeries("interarrival", hourlyMedian(buckets, "s", "gaps"), "Median interarrival (s)");
}
function renderCompletionGap(rows) {
  const ordered = rows.map(row => ({time: timestampMillis(row), latency: row.latency_ms}))
    .filter(item => Number.isFinite(item.time) && Number.isFinite(item.latency))
    .sort((a,b)=>a.time-b.time);
  const buckets = new Map();
  for (let i=1; i<ordered.length; i++) {
    const previous = ordered[i-1], later = ordered[i];
    const hour = Math.floor(later.time / 3600000) * 3600000;
    if (!buckets.has(hour)) buckets.set(hour, []);
    buckets.get(hour).push(later.time - (previous.time + previous.latency));
  }
  renderSeries("completion-gap", hourlyMedian(buckets, "ms", "gaps"), "Median signed gap (ms)", true);
}
function render() {
  const rows = matchingRows();
  const entry = DATA[datasetSelect.value];
  document.getElementById("summary").textContent = entry.label + ": " + rows.length.toLocaleString() + " of " + currentRows().length.toLocaleString() + " rows match the filters.";
  renderDescribe(rows);
  renderThresholdAnalysis(rows);
  renderHistogram(rows);
  renderTimeline(rows);
  renderRequestCount(rows);
  renderInFlight(rows);
  renderInterarrival(rows);
  renderCompletionGap(rows);
}
for (const id of dimensionIds) document.getElementById(id).addEventListener("change", () => { updateOptions(); render(); });
datasetSelect.addEventListener("change", () => { updateOptions(); render(); });
document.getElementById("measure").addEventListener("change", render);
document.getElementById("log-scale").addEventListener("change", render);
document.getElementById("bucket-size").addEventListener("change", render);
document.getElementById("clear").addEventListener("click", () => {
  for (const id of dimensionIds) document.getElementById(id).value = ALL;
  updateOptions();
  render();
});
updateOptions();
render();
</script>
</body>
</html>
'''


def main():
    data = json.dumps(read_logs(), ensure_ascii=False, separators=(",", ":"))
    data = data.replace("</script", "<\\/script")
    output = HERE / "gateway_log_dashboard.html"
    output.write_text(HTML.replace("__DATA__", data), encoding="utf-8")
    print(f"Created {output}")


if __name__ == "__main__":
    main()
