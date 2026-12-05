import { AlertCircle, FileSpreadsheet, UploadCloud } from "lucide-react";
import type { ReactNode } from "react";

export const decimal = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });
export const integer = new Intl.NumberFormat("en");
const percentage = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });

export function percent(value: number | null | undefined) {
  return value == null ? "—" : percentage.format(value);
}

export function value(value: number | null | undefined) {
  return value == null ? "—" : decimal.format(value);
}

export function Status({ status }: { status: string }) {
  return <span className={`status status-${status}`}><span />{status.replaceAll("_", " ")}</span>;
}

export function Notice({ children, kind = "error" }: { children?: ReactNode; kind?: "error" | "success" | "info" }) {
  if (!children) return null;
  return (
    <div className={`notice notice-${kind}`} role={kind === "error" ? "alert" : "status"}>
      <AlertCircle size={17} aria-hidden /> <span>{children}</span>
    </div>
  );
}

export function FilePicker({ file, onFile, label }: {
  file: File | null;
  onFile: (file: File | null) => void;
  label: string;
}) {
  return (
    <label className="file-picker" aria-label={label}>
      <input
        type="file"
        accept=".csv,text/csv"
        aria-label={label}
        onChange={(event) => onFile(event.currentTarget.files?.[0] ?? null)}
      />
      <span className="file-icon">{file ? <FileSpreadsheet size={23} /> : <UploadCloud size={23} />}</span>
      <span className="file-title">{file ? file.name : "Choose a CSV file"}</span>
      <span className="muted">{file ? `${decimal.format(file.size / 1024)} KB · Click to replace` : "UTF-8 CSV, up to 10 MiB"}</span>
    </label>
  );
}
