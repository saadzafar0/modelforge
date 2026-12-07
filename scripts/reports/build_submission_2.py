"""Build the Deliverable 2 PDF and ZIP from real evidence files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer
import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBMISSION = ROOT / 'submission/deliverable_2'
DIAGRAM = """
digraph ModelForge {
  graph [rankdir=LR, bgcolor=white, nodesep=0.55, ranksep=0.6, pad=0.15];
  node [shape=box, style="rounded,filled", color="#b9c8d7", fillcolor="#f2f6fa",
        fontname="Helvetica", fontcolor="#16263a", fontsize=13, margin="0.20,0.16"];
  edge [color="#62768c", arrowsize=0.75];
  Dashboard [label="Next.js\nDashboard"];
  API [label="FastAPI\nJobs and inference"];
  State [label="Local SQLite\nand model cache"];
  Worker [label="Sequential CPU\nTraining worker"];
  DVC [label="DagsHub\nDVC storage"];
  MLflow [label="DagsHub\nMLflow registry"];
  Prometheus [label="Prometheus\nScrape and query"];
  Repo [label="GitHub\nPush or pull request"];
  CI [label="Actions\nLint, pytest, build"];
  Hub [label="Docker Hub\nCommit-tagged images"];
  Dashboard -> API -> State -> Worker [dir=both];
  Worker -> DVC [dir=both];
  Worker -> MLflow [dir=both];
  Prometheus -> API;
  API -> Prometheus;
  Repo -> CI -> Hub;
  {rank=same; Dashboard; Repo}
  {rank=same; API; CI}
  {rank=same; State; Hub}
}
"""


def build(output: Path, evidence: Path, live_url: str | None):
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / 'ModelForge_Deliverable_2.pdf'
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='EvidenceCaption', parent=styles['BodyText'], spaceAfter=8, textColor=colors.HexColor('#40566e')))
    team = yaml.safe_load((ROOT / 'configs/report.yaml').read_text())['team']
    ci_file = evidence / 'ci_run.json'
    ci = json.loads(ci_file.read_text()) if ci_file.is_file() else {}
    story = []

    def paragraph(text, style='BodyText'):
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 8))

    def scaled_image(path, height):
        width, pixels = ImageReader(str(path)).getSize()
        scale = min(480 / width, height / pixels)
        return Image(str(path), width=width * scale, height=pixels * scale)

    def picture(path, height):
        story.append(scaled_image(path, height))
        story.append(Spacer(1, 8))

    def capture(filename, caption, height=250):
        path = evidence / filename
        if path.is_file():
            story.append(KeepTogether([Paragraph(caption, styles['Heading3']),
                                       scaled_image(path, height), Spacer(1, 8)]))
        else:
            paragraph(f'{caption} · Evidence pending.', 'EvidenceCaption')

    with TemporaryDirectory(prefix='modelforge-report-') as work:
        diagram = Path(work) / 'architecture.png'
        subprocess.run(['dot', '-Tpng', '-Gdpi=180', '-o', str(diagram)], input=DIAGRAM, text=True, check=True)
        paragraph('ModelForge', 'Title')
        paragraph('Deliverable 2 · Local productionization', 'Heading2')
        paragraph(' · '.join(f'{escape(person["name"])} ({escape(person["student_id"])})' for person in team))
        paragraph('<a href="https://github.com/saadzafar0/modelforge" color="#184e88">GitHub repository</a> · '
                  '<a href="https://dagshub.com/saadzafar0/modelforge.mlflow" color="#184e88">DagsHub MLflow</a>')
        if live_url:
            url = escape(live_url, {'"': '&quot;'})
            paragraph(f'<a href="{url}" color="#184e88">Live application</a>')
        else:
            paragraph('Public endpoint evidence is scheduled for the hosting milestone.')
        paragraph('Project summary', 'Heading2')
        paragraph('ModelForge accepts labeled CSVs for tabular classification. It versions input data using DVC, '
                  'trains a baseline and searches for neural network architectures on CPU. Validation macro F1 '
                  'ranks candidates, with fewer parameters breaking ties. Held-out metrics support the model comparison.')
        paragraph('The Next.js dashboard calls a FastAPI backend for CSV validation, inference, and job control. '
                  'A CPU worker trains models, MLflow stores experiments and versions, and Prometheus supplies service '
                  'metrics. Operators activate verified '
                  'models explicitly and can restore the prior version.')
        paragraph('Architecture', 'Heading2')
        picture(diagram, 285)
        paragraph('DVC links input revisions to training jobs. The registry supplies verified model versions. The API serves '
                  'a cached artifact and records monitoring aggregates. GitHub Actions verifies and publishes container images.')
        story.append(PageBreak())
        paragraph('Clean build and CI verification', 'Heading1')
        if ci.get('conclusion') == 'success':
            url = escape(ci['url'], {'"': '&quot;'})
            revision = escape(ci['headSha'][:12])
            paragraph(f'<a href="{url}" color="#184e88">Passing GitHub Actions run</a> for commit <b>{revision}</b>. '
                      'The workflow ran tests and lint, built both images, and checked all four Compose services. '
                      'It pushed the verified backend and frontend images to Docker Hub. Image tags and digests '
                      'are included in the evidence bundle.')
        capture('01_ci.png', 'GitHub Actions verification and image publication', 228)
        capture('02_containers.png', 'Docker Compose services running on the GitHub Actions runner', 228)
        story.append(PageBreak())
        paragraph('Next.js dashboard', 'Heading1')
        paragraph('The dashboard scored three CSV rows with the registered Wisconsin benchmark. '
                  'The local monitoring demonstration uses synthetic shifted inputs to trigger a drift alert.')
        capture('04_dashboard.png', 'Batch predictions in the Next.js interface', 245)
        capture('03_monitoring.png', 'Service metrics and a measured drift alert', 245)
        story.append(PageBreak())
        paragraph('FastAPI inference', 'Heading1')
        paragraph('The same active version is available through the prediction API. The response includes the '
                  'model version, predicted label, and probability for each class.')
        capture('05_api.png', 'Successful local prediction request in the FastAPI documentation', 290)
        if live_url or (evidence / '06_live.png').is_file():
            capture('06_live.png', 'Hosted endpoint or dashboard')
        SimpleDocTemplate(str(pdf), pagesize=A4, title='ModelForge Deliverable 2').build(story)

    archive = output / 'ModelForge_Deliverable_2.zip'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED) as bundle:
        bundle.write(pdf, pdf.name)
        for path in sorted(evidence.glob('*')):
            if path.is_file() and path.suffix.lower() in {'.png', '.txt', '.json'}:
                bundle.write(path, f'evidence/{path.name}')
    return pdf, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=SUBMISSION / 'evidence')
    parser.add_argument('--output', type=Path, default=SUBMISSION)
    parser.add_argument('--live-url')
    args = parser.parse_args()
    for path in build(args.output, args.evidence, args.live_url):
        print(path)


if __name__ == '__main__':
    main()
