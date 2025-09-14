# SmartOps Dashboard (MVP)

Kleines Dashboard mit zwei Modulen:
- Rechnungs-Anomalieerkennung (CSV -> Score/Flag, Filter, Export)
- Ressourcen-/Mitarbeiter-Zuordnung (Greedy-Optimizer, Übersicht, Export)

UI: Linke Navigation wie im Screenshot (Python, C++, Projekte). Polyglott-Pfad via optionaler C++-Scoring-Lib ist vorgesehen (Stub in der UI).

## Schnellstart

1) Python-Umgebung vorbereiten

```
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) App starten

```
python app.py
```

Öffne anschließend http://localhost:3000

## Datenformate

- data/invoices.csv
  - Spalten: `invoice_id, supplier, amount, vat, weekday, lead_time_days, cost_center`
- data/people.csv
  - Spalten: `name, seniority, skills, cost_per_day, availability`
  - `skills`: JSON-Liste (z. B. ["python","sql"]) oder Komma-separiert
- data/projects.csv
  - Spalten: `project, required_skills, budget_per_day`
  - `required_skills`: JSON-Liste oder Komma-separiert

Die Seite „Einstellungen“ erlaubt CSV-Uploads, die in `data/` abgelegt werden.

## Algorithmen (MVP)

- Anomalie-Score: robuste Z-Scores (Median + MAD) auf Features `log(amount)`, `vat`, `lead_time_days`. Score 0–100 (höher = auffälliger). Flag bei ≥80.
- Zuordnung: einfacher Greedy-Ansatz mit Kostenfunktion:
  - `cost = cost_per_day + 120*missing_skills - seniority_bonus - 80*Jaccard(skills)`
  - Budget ist Soft Constraint (Warnung bei Überschreitung)

Hinweis: Für ein produktives Setup kann der Greedy-Ansatz durch ein ILP (pulp/OR-Tools) oder Hungarian ersetzt und die Anomalieerkennung durch IsolationForest/LOF ergänzt werden.

## Export

- Invoices: `/invoices/export` → `invoices_scored.csv`
- Assignments: `/resources/export` → `assignments.csv`

## Struktur

- `app.py` – Flask-App und Logik
- `templates/` – UI (Jinja)
- `data/` – Seed-CSV-Dateien

## Optional (C++)

Eine kleine C++-Shared-Lib könnte z. B. einen Skill-Match-Score liefern und via `ctypes` eingebunden werden. UI-Platzhalter ist vorhanden; Implementierung nicht Teil dieses MVPs.

## Lizenz

Nur zu Demo-/MVP-Zwecken.
