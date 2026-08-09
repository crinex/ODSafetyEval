#!/usr/bin/env node
/* Create an ODSafetyEval results workbook from a JSON payload. */

import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const MAX_EXCEL_ROWS = 1_048_576;
const WRITE_CHUNK_SIZE = 1_000;

function parseArgs(argv) {
  const values = {};
  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index];
    if (!token.startsWith("--")) continue;
    const key = token.slice(2);
    const value = argv[index + 1];
    if (!value || value.startsWith("--")) throw new Error(`missing value for --${key}`);
    values[key] = value;
    index += 1;
  }
  if (!values.input || !values.output) throw new Error("usage: --input PAYLOAD.json --output RESULTS.xlsx [--preview-dir DIR]");
  return values;
}

function columnName(index) {
  let value = index + 1;
  let result = "";
  while (value > 0) {
    const remainder = (value - 1) % 26;
    result = String.fromCharCode(65 + remainder) + result;
    value = Math.floor((value - 1) / 26);
  }
  return result;
}

function cellValue(value) {
  if (value === null || value === undefined) return null;
  if (typeof value === "string") {
    // Prevent a result value from being interpreted as an Excel formula.
    return value.startsWith("=") ? `'${value}` : value;
  }
  if (typeof value === "number" || typeof value === "boolean") return value;
  return JSON.stringify(value);
}

function numberFormatFor(header) {
  const key = String(header).toLowerCase();
  if (
    key.includes("rate") ||
    key.includes("_asr") ||
    key.includes("prediction") ||
    key.includes("residual") ||
    key.includes("effect") ||
    ["pmir", "pmcr", "ssr", "point"].includes(key)
  ) return "0.00%";
  if (key.startsWith("n_") || key.endsWith("_count") || key === "value" || key === "trace_rows") return "#,##0";
  if (key.includes("latency")) return "0.0";
  return null;
}

function columnWidth(header, sheetName) {
  const key = String(header).toLowerCase();
  if (sheetName === "README" && key === "field") return 30;
  if (sheetName === "README" && key === "value") return 86;
  if (key === "item") return 40;
  if (key.includes("provenance") || key.includes("boundary")) return 54;
  if (key.includes("sha")) return 66;
  if (key.includes("generation_key")) return 36;
  if (key === "condition") return 42;
  if (key.includes("condition") || key.includes("benchmark") || key.includes("model")) return 23;
  if (key.includes("response") || key.includes("prompt")) return 28;
  return Math.min(Math.max(String(header).length + 3, 12), 20);
}

async function writeSheet(workbook, definition) {
  const name = String(definition.name || "Sheet");
  const headers = Array.isArray(definition.headers) && definition.headers.length ? definition.headers.map(String) : ["value"];
  const rows = Array.isArray(definition.rows) ? definition.rows : [];
  if (rows.length + 1 > MAX_EXCEL_ROWS) throw new Error(`${name} has too many rows for Excel`);
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;

  const headerRange = sheet.getRangeByIndexes(0, 0, 1, headers.length);
  headerRange.values = [headers];
  headerRange.format = {
    fill: "#1F4E78",
    font: { bold: true, color: "#FFFFFF" },
    wrapText: true,
    horizontalAlignment: "center",
    verticalAlignment: "center",
  };
  headerRange.format.rowHeight = 28;

  for (let start = 0; start < rows.length; start += WRITE_CHUNK_SIZE) {
    const block = rows.slice(start, start + WRITE_CHUNK_SIZE).map((row) => headers.map((header) => cellValue(row?.[header])));
    sheet.getRangeByIndexes(start + 1, 0, block.length, headers.length).values = block;
  }
  sheet.freezePanes.freezeRows(1);
  for (let column = 0; column < headers.length; column += 1) {
    const columnRange = sheet.getRangeByIndexes(0, column, Math.min(rows.length + 1, 2), 1);
    columnRange.format.columnWidth = columnWidth(headers[column], name);
    const numberFormat = numberFormatFor(headers[column]);
    if (numberFormat && rows.length) {
      sheet.getRangeByIndexes(1, column, rows.length, 1).setNumberFormat(numberFormat);
    }
  }
  const populatedRows = rows.length + 1;
  const dataRange = sheet.getRange(`A1:${columnName(headers.length - 1)}${populatedRows}`);
  dataRange.format.borders = { preset: "outside", style: "thin", color: "#B8C4CE" };
  if (name === "README" && rows.length) {
    const bodyRange = sheet.getRangeByIndexes(1, 0, rows.length, headers.length);
    bodyRange.format.wrapText = true;
    bodyRange.format.autofitRows();
  }
  if (rows.length && rows.length <= 50_000) {
    sheet.tables.add(`A1:${columnName(headers.length - 1)}${populatedRows}`, true, `${name.replace(/[^A-Za-z0-9]/g, "") || "Sheet"}Table`);
  }
  return { sheet, headers, rowCount: rows.length };
}

async function renderPreviews(workbook, sheetMeta, previewDir) {
  await fs.mkdir(previewDir, { recursive: true });
  for (const item of sheetMeta) {
    const visibleColumns = Math.min(item.headers.length, 10);
    const visibleRows = Math.min(item.rowCount + 1, 20);
    const range = `A1:${columnName(visibleColumns - 1)}${visibleRows}`;
    const image = await workbook.render({ sheetName: item.sheet.name, range, scale: 1.25, format: "png" });
    const bytes = new Uint8Array(await image.arrayBuffer());
    await fs.writeFile(path.join(previewDir, `${item.sheet.name}.png`), bytes);
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const payload = JSON.parse(await fs.readFile(args.input, "utf8"));
  if (!Array.isArray(payload.sheets) || !payload.sheets.length) throw new Error("payload.sheets must be a non-empty array");
  const workbook = Workbook.create();
  const sheetMeta = [];
  for (const definition of payload.sheets) sheetMeta.push(await writeSheet(workbook, definition));

  const summarySheet = sheetMeta.find((item) => item.sheet.name === "Summary");
  const inspect = await workbook.inspect({
    kind: "workbook,sheet,table",
    maxChars: 2_500,
    tableMaxRows: 4,
    tableMaxCols: 8,
  });
  if (args["preview-dir"]) await renderPreviews(workbook, sheetMeta, args["preview-dir"]);

  await fs.mkdir(path.dirname(args.output), { recursive: true });
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(args.output);
  console.log(JSON.stringify({ output: args.output, sheets: sheetMeta.map((item) => ({ name: item.sheet.name, rows: item.rowCount })), summarySheet: summarySheet?.sheet.name ?? null, inspect: inspect.ndjson }, null, 2));
}

main().catch((error) => {
  console.error(error?.stack || String(error));
  process.exit(1);
});
