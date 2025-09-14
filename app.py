import csv
import io
import json
import math
import os
from datetime import datetime
from typing import Dict, List, Tuple

from flask import (
    Flask,
    Response,
    redirect,
    render_template,
    request,
    url_for,
)

APP_TITLE = "SmartOps Dashboard"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
INVOICE_CSV = os.path.join(DATA_DIR, "invoices.csv")
PEOPLE_CSV = os.path.join(DATA_DIR, "people.csv")
PROJECTS_CSV = os.path.join(DATA_DIR, "projects.csv")

app = Flask(__name__)

def ensure_data_dir():
    os.makedirs(DATA_DIR, exist_ok=True)

def parse_float(x: str) -> float:
    """Parse a numeric string into a float.

    Supports spaces/NBSP, thousands separators ('.' or ' '), euro sign,
    and decimal comma.

    Args:
        x: Input number (e.g. "1.234,56 €", "1,234.56", "  12 345  ").

    Returns:
        Parsed value as float, or 0.0 if invalid.
    """
    if x is None:
        return 0.0
    s = str(x).strip()
    if not s:
        return 0.0
    s = s.replace(" ", "").replace("€", "").replace(",", ".")
    try:
        return float(s)
    except Exception:
        return 0.0


def parse_int(x: str) -> int:
    """Parse a numeric string into an int.

    Supports spaces/NBSP, thousands separators ('.' or ' '), euro sign,
    and decimal comma.

    Args:
        x: Input number (e.g. "1.234,56 €", "1,234.56", "  12 345  ").

    Returns:
        Parsed integer value, or 0 if invalid.
    """
    try:
        return int(parse_float(x))
    except Exception:
        return 0


def robust_stats(values: List[float]) -> Tuple[float, float]:
    """Compute robust statistics (median and MAD-based scale).

    Uses median as location and scaled MAD (1.4826 * MAD) as scale,
    with simple fallbacks for empty or degenerate inputs.

    Args:
        values: Sequence of numeric values (NaNs ignored).

    Returns:
        Tuple of (median, scale) where scale approximates a robust
        standard-deviation-like measure.
    """
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return 0.0, 1.0
    vals_sorted = sorted(vals)
    n = len(vals_sorted)
    median = vals_sorted[n // 2] if n % 2 == 1 else 0.5 * (
        vals_sorted[n // 2 - 1] + vals_sorted[n // 2]
    )
    mad_vals = [abs(v - median) for v in vals_sorted]
    mad_vals_sorted = sorted(mad_vals)
    mad = (
        mad_vals_sorted[n // 2]
        if n % 2 == 1
        else 0.5 * (mad_vals_sorted[n // 2 - 1] + mad_vals_sorted[n // 2])
    )
    madn = mad * 1.4826 if mad > 1e-9 else max(1.0, median or 1.0)
    return median, madn


def robust_z(val: float, median: float, scale: float) -> float:
    """Compute a robust z-score with safe scaling.

    Uses provided median and robust scale; guards against near-zero scale
    to avoid division errors.

    Args:
        val: Input value.
        median: Robust location (typically median).
        scale: Robust scale (e.g., 1.4826 * MAD).

    Returns:
        Robust z-score (0.0 if scale is ~0).
    """
    if scale <= 1e-12:
        return 0.0
    return (val - median) / scale


def normalize_score(x: float, cap: float = 5.0) -> float:
    """Normalize an absolute score to the 0–100 range.

    Caps |x| at `cap` and scales linearly to [0, 100],
    rounding to one decimal place.

    Args:
        x: Raw score (e.g., z-score magnitude).
        cap: Upper bound for |x| before normalization.

    Returns:
        Normalized score in [0, 100].
    """
    y = min(abs(x), cap) / cap
    return round(100.0 * y, 1)


def read_csv(path: str) -> List[Dict[str, str]]:
    """Read a CSV file into a list of dictionaries.

    Returns an empty list if the file does not exist. Reads with UTF-8
    encoding and uses csv.DictReader to map headers to values.

    Args:
        path: Filesystem path to the CSV file.

    Returns:
        A list of row dictionaries keyed by column header.
    """
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [dict(row) for row in reader]


def write_csv(path: str, rows: List[Dict[str, str]]):
    """Write a list of dict rows to a CSV file.

    Uses the keys of the first row as headers. Overwrites the file if it
    exists. Writes UTF-8 with newline normalization.

    Args:
        path: Destination filesystem path.
        rows: List of row dictionaries to write.

    Returns:
        None. Does nothing if `rows` is empty.
    """
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def load_invoices() -> List[Dict]:
    """Load and normalize invoice rows from CSV.

    Reads `data/invoices.csv`, parses numeric fields via `parse_float`/`parse_int`,
    and harmonizes column names (supports `id`/`invoice_id` and `lead_time`/`lead_time_days`).

    Returns:
        List of invoice dicts with keys: invoice_id, supplier, amount, vat,
        weekday, lead_time_days, cost_center.
    """
    rows = read_csv(INVOICE_CSV)
    result = []
    for r in rows:
        amount = parse_float(r.get("amount"))
        vat = parse_float(r.get("vat"))
        weekday = r.get("weekday") or ""
        lead_time = parse_int(r.get("lead_time_days") or r.get("lead_time") or 0)
        result.append(
            {
                "invoice_id": r.get("invoice_id") or r.get("id") or "",
                "supplier": r.get("supplier") or "",
                "amount": amount,
                "vat": vat,
                "weekday": weekday,
                "lead_time_days": lead_time,
                "cost_center": r.get("cost_center") or "",
            }
        )
    return result


def score_invoices(invoices: List[Dict]) -> List[Dict]:
    """Compute anomaly scores for invoices using robust features.

    Uses robust z-scores on features log(amount), vat, and lead_time_days,
    combines them with weighted Euclidean norm, and normalizes to [0,100].
    Flags invoices with score ≥ 80 as suspicious.

    Args:
        invoices: List of normalized invoice dicts as from `load_invoices()`.

    Returns:
        List of invoice dicts enriched with `anomaly_score` (float) and
        `flagged` (bool).
    """
    if not invoices:
        return []
    amount_log = [math.log1p(max(0.0, inv["amount"])) for inv in invoices]
    vat_vals = [inv.get("vat", 0.0) for inv in invoices]
    lt_vals = [inv.get("lead_time_days", 0) for inv in invoices]

    am_m, am_s = robust_stats(amount_log)
    vt_m, vt_s = robust_stats(vat_vals)
    lt_m, lt_s = robust_stats(lt_vals)

    scored = []
    for inv, al, vt, lt in zip(invoices, amount_log, vat_vals, lt_vals):
        z1 = robust_z(al, am_m, am_s)
        z2 = robust_z(vt, vt_m, vt_s)
        z3 = robust_z(lt, lt_m, lt_s)
        combined = math.sqrt((1.6 * z1) ** 2 + (1.0 * z2) ** 2 + (1.2 * z3) ** 2)
        score = normalize_score(combined, cap=5.0)
        flagged = score >= 80.0
        inv2 = dict(inv)
        inv2.update({"anomaly_score": score, "flagged": flagged})
        scored.append(inv2)
    return scored


def filter_invoices(invoices: List[Dict], supplier: str, cost_center: str) -> List[Dict]:
    """Filter invoices by supplier and cost center.

    Performs case-insensitive exact matches. Empty filters are ignored
    and the original list is returned unchanged.

    Args:
        invoices: List of invoice dicts (as from `score_invoices`).
        supplier: Supplier name to match (case-insensitive), or empty.
        cost_center: Cost center to match (case-insensitive), or empty.

    Returns:
        Filtered list of invoices.
    """
    out = invoices
    if supplier:
        out = [x for x in out if (x.get("supplier") or "").lower() == supplier.lower()]
    if cost_center:
        out = [x for x in out if (x.get("cost_center") or "").lower() == cost_center.lower()]
    return out

def parse_skills(raw: str) -> List[str]:
    """Parse a skills field into a normalized list of tokens.

    Accepts a JSON array (e.g., ["python", "sql"]) or a comma/semicolon-
    separated string (e.g., "python, flask; SQL"). Trims whitespace and
    lowercases tokens. Returns an empty list for empty/invalid inputs.

    Args:
        raw: Skills value as JSON list or delimited string.

    Returns:
        List of normalized skill tokens (lowercase).
    """
    if not raw:
        return []
    s = str(raw).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            return [str(v).strip().lower() for v in obj]
    except Exception:
        pass
    parts = [p.strip().lower() for p in s.replace(";", ",").split(",") if p.strip()]
    return parts


def load_people() -> List[Dict]:
    """Load and normalize people rows from CSV.

    Reads `data/people.csv`, parses `skills` via `parse_skills`,
    `cost_per_day` via `parse_float`, and `availability` via `parse_int`.
    Lowercases `seniority` and returns a normalized list.

    Returns:
        List of people dicts with keys: name, seniority, skills,
        cost_per_day, availability_pct.
    """
    rows = read_csv(PEOPLE_CSV)
    people = []
    for r in rows:
        skills = parse_skills(r.get("skills") or r.get("skills_json") or "")
        people.append(
            {
                "name": r.get("name") or "",
                "seniority": (r.get("seniority") or "mid").lower(),
                "skills": skills,
                "cost_per_day": parse_float(r.get("cost_per_day")),
                "availability_pct": parse_int(r.get("availability") or r.get("availability_pct") or 100),
            }
        )
    return people


def load_projects() -> List[Dict]:
    """Load and normalize project rows from CSV.

    Reads `data/projects.csv`, parses `required_skills` via `parse_skills`,
    and `budget_per_day` via `parse_float`. Harmonizes keys to
    `name`, `required_skills`, and `max_daily_budget`.

    Returns:
        List of project dicts with keys: name, required_skills,
        max_daily_budget.
    """
    rows = read_csv(PROJECTS_CSV)
    projects = []
    for r in rows:
        req = parse_skills(r.get("required_skills") or r.get("required_skills_json") or "")
        projects.append(
            {
                "name": r.get("project") or r.get("name") or "",
                "required_skills": req,
                "max_daily_budget": parse_float(r.get("budget_per_day") or r.get("max_daily_budget")),
            }
        )
    return projects


def seniority_bonus(seniority: str) -> float:
    """Return a bonus amount based on seniority label.

    Maps labels to fixed bonuses: junior→0, mid→50, senior→100.
    Any other label yields a small default bonus.

    Args:
        seniority: Seniority label (e.g., "junior", "mid", "senior").

    Returns:
        Bonus value as float.
    """
    s = (seniority or "").lower()
    if s.startswith("jun"):
        return 0.0
    if s.startswith("mid"):
        return 50.0
    if s.startswith("sen"):
        return 100.0
    return 30.0


def penalty_missing_skills(person_skills: List[str], project_skills: List[str]) -> float:
    """Compute penalty for missing required skills.

    Case-insensitive comparison between person and project skills. Applies
    a fixed penalty per missing required skill.

    Args:
        person_skills: Skills available on the person.
        project_skills: Skills required by the project.

    Returns:
        Penalty value as float (120.0 per missing skill).
    """
    p = set([s.lower() for s in person_skills])
    q = set([s.lower() for s in project_skills])
    missing = [s for s in q if s not in p]
    return 120.0 * len(missing)


def jaccard(person_skills: List[str], project_skills: List[str]) -> float:
    """Compute Jaccard similarity between two skill lists.

    Case-insensitive token sets. Returns 1.0 if both are empty, 0.0 if one is
    empty, otherwise |P∩Q| / |P∪Q|.

    Args:
        person_skills: Skills available on the person.
        project_skills: Skills required by the project.

    Returns:
        Jaccard similarity in [0.0, 1.0].
    """
    p = set([s.lower() for s in person_skills])
    q = set([s.lower() for s in project_skills])
    if not p and not q:
        return 1.0
    if not p or not q:
        return 0.0
    return len(p & q) / float(len(p | q))


def assignment_cost(person: Dict, project: Dict) -> float:
    """Compute assignment cost for a person–project pairing.

    Scoring formula:
        cost_per_day + penalty_missing_skills(person, project)
        - seniority_bonus(person) - 80 * Jaccard(person.skills, project.skills)

    Lower is better.

    Args:
        person: Dict with keys: name, skills, seniority, cost_per_day.
        project: Dict with keys: name, required_skills, max_daily_budget.

    Returns:
        Cost score as float (lower implies a better match).
    """
    base = float(person.get("cost_per_day", 0.0))
    pen = penalty_missing_skills(person.get("skills", []), project.get("required_skills", []))
    bonus = seniority_bonus(person.get("seniority"))
    jac = jaccard(person.get("skills", []), project.get("required_skills", []))
    reward = 80.0 * jac
    return base + pen - bonus - reward


def greedy_assign(people: List[Dict], projects: List[Dict]) -> Tuple[List[Dict], List[str]]:
    """Greedy assignment of people to projects by cost score.

    Iterates projects and picks the best currently available person by
    `assignment_cost`. Applies a soft budget check (15% tolerance) and
    records warnings on overflow. Each person is assigned at most once.

    Args:
        people: List of person dicts from `load_people()`.
        projects: List of project dicts from `load_projects()`.

    Returns:
        Tuple (assignments, warnings). Assignments contain rows with
        project, person, seniority, daily_cost, score_cost, budget, note.
    """
    assigned = []
    warnings = []
    used = set()
    for proj in projects:
        ranked = sorted(
            [
                (
                    assignment_cost(p, proj),
                    p,
                )
                for p in people
                if p.get("availability_pct", 0) > 0 and p.get("name") not in used
            ],
            key=lambda x: x[0],
        )
        match = None
        for cost, person in ranked:
            budget = float(proj.get("max_daily_budget", 0.0))
            if budget <= 0 or cost <= budget * 1.15:
                match = (cost, person)
                break
        if match:
            cost, person = match
            used.add(person.get("name"))
            overflow = ""
            budget = float(proj.get("max_daily_budget", 0.0))
            if budget > 0 and cost > budget:
                overflow = f"OVER BUDGET by {cost - budget:.0f}"
                warnings.append(
                    f"{proj['name']}: assignment exceeds budget (cost {cost:.0f} vs budget {budget:.0f})"
                )
            assigned.append(
                {
                    "project": proj.get("name"),
                    "person": person.get("name"),
                    "seniority": person.get("seniority"),
                    "daily_cost": round(float(person.get("cost_per_day", 0.0)), 2),
                    "score_cost": round(float(cost), 2),
                    "budget": round(budget, 2),
                    "note": overflow,
                }
            )
        else:
            warnings.append(f"{proj['name']}: no available person found")
            assigned.append(
                {
                    "project": proj.get("name"),
                    "person": "-",
                    "seniority": "-",
                    "daily_cost": 0.0,
                    "score_cost": 0.0,
                    "budget": round(float(proj.get("max_daily_budget", 0.0)), 2),
                    "note": "UNASSIGNED",
                }
            )
    return assigned, warnings

@app.route("/")
def index():
    """Dashboard landing view.

    Aggregates anomaly counts from scored invoices and summarizes resource
    assignment status using a greedy matcher. Renders the main dashboard.

    Returns:
        Rendered dashboard HTML response.
    """
    ensure_data_dir()
    invoices = score_invoices(load_invoices())
    anomalies_today = sum(1 for inv in invoices if inv.get("flagged"))
    people = load_people()
    projects = load_projects()
    assigned, warns = greedy_assign(people, projects)
    unassigned = sum(1 for a in assigned if a.get("person") == "-")
    return render_template(
        "dashboard.html",
        title=APP_TITLE,
        anomalies_today=anomalies_today,
        open_assignments=unassigned,
        assignment_sample=assigned[:5],
    )


@app.route("/invoices")
def invoices_view():
    """Invoices page with filtering and export link.

    Reads optional query params `supplier` and `cost_center`, computes
    anomaly scores, applies filters, and renders the invoice table view.

    Returns:
        Rendered invoices HTML response.
    """
    supplier = request.args.get("supplier", "").strip()
    cost_center = request.args.get("cost_center", "").strip()
    invoices = score_invoices(load_invoices())
    invoices = filter_invoices(invoices, supplier, cost_center)
    suppliers = sorted({inv.get("supplier") or "" for inv in invoices})
    cost_centers = sorted({inv.get("cost_center") or "" for inv in invoices})
    return render_template(
        "invoices.html",
        title=APP_TITLE,
        invoices=invoices,
        supplier_filter=supplier,
        cost_center_filter=cost_center,
        suppliers=suppliers,
        cost_centers=cost_centers,
    )


@app.route("/invoices/export")
def invoices_export():
    """Export scored invoices as CSV.

    Computes anomaly scores, writes them into an in-memory CSV including
    `anomaly_score` and `flagged`, and returns it as a file download.

    Returns:
        Flask Response with text/csv content and attachment headers.
    """
    invoices = score_invoices(load_invoices())
    output = io.StringIO()
    fieldnames = [
        "invoice_id",
        "supplier",
        "amount",
        "vat",
        "weekday",
        "lead_time_days",
        "cost_center",
        "anomaly_score",
        "flagged",
    ]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for inv in invoices:
        row = {k: inv.get(k, "") for k in fieldnames}
        writer.writerow(row)
    csv_data = output.getvalue()
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=invoices_scored.csv"},
    )


@app.route("/resources")
def resources_view():
    """Resources page with suggested assignments and summary.

    Loads people and projects, runs `greedy_assign` to produce a proposal,
    computes a total cost summary, and renders the resources view.

    Returns:
        Rendered resources HTML response.
    """
    people = load_people()
    projects = load_projects()
    assignments, warnings = greedy_assign(people, projects)
    total_cost = sum(a.get("daily_cost", 0.0) for a in assignments if a.get("person") != "-")
    return render_template(
        "resources.html",
        title=APP_TITLE,
        people=people,
        projects=projects,
        assignments=assignments,
        warnings=warnings,
        total_cost=round(total_cost, 2),
    )


@app.route("/resources/export")
def resources_export():
    """Export proposed assignments as CSV.

    Runs `greedy_assign` and serializes assignments to an in-memory CSV
    with fields: project, person, seniority, daily_cost, score_cost, budget, note.

    Returns:
        Flask Response with text/csv content and attachment headers.
    """
    people = load_people()
    projects = load_projects()
    assignments, _ = greedy_assign(people, projects)
    output = io.StringIO()
    fieldnames = ["project", "person", "seniority", "daily_cost", "score_cost", "budget", "note"]
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    for a in assignments:
        writer.writerow({k: a.get(k, "") for k in fieldnames})
    csv_data = output.getvalue()
    return Response(
        csv_data,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=assignments.csv"},
    )


@app.route("/settings", methods=["GET", "POST"])
def settings_view():
    """Settings page for CSV upload and data presence status.

    GET renders the settings view including flags for existing CSV files.
    POST accepts a CSV file upload for one of: invoices, people, projects,
    and stores it under the `data/` directory.

    Returns:
        Rendered settings HTML response (GET) or redirect back to settings (POST).
    """
    ensure_data_dir()
    message = ""
    if request.method == "POST":
        filetype = request.form.get("filetype")
        file = request.files.get("file")
        if file and filetype in {"invoices", "people", "projects"}:
            path = {
                "invoices": INVOICE_CSV,
                "people": PEOPLE_CSV,
                "projects": PROJECTS_CSV,
            }[filetype]
            file.save(path)
            message = f"Uploaded {filetype}."
        else:
            message = "No file selected or invalid type."
        return redirect(url_for("settings_view"))
    return render_template(
        "settings.html",
        title=APP_TITLE,
        has_invoices=os.path.exists(INVOICE_CSV),
        has_people=os.path.exists(PEOPLE_CSV),
        has_projects=os.path.exists(PROJECTS_CSV),
        message=message,
    )


if __name__ == "__main__":
    ensure_data_dir()
    port = int(os.environ.get("PORT", 3000))
    app.run(host="0.0.0.0", port=port, debug=True)
