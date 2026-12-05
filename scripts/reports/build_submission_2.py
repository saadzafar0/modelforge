"""Build the Deliverable 2 PDF and ZIP from real evidence files."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer
import yaml

ROOT = Path(__file__).resolve().parents[2]
SUBMISSION = ROOT / 'submission/deliverable_2'
EVIDENCE = [
    ('01_ci.png', 'GitHub Actions and image publication'),
    ('02_containers.png', 'Running local containers · host-network smoke check'),
    ('03_monitoring.png', 'Local monitoring'),
    ('04_dashboard.png', 'Local prediction dashboard'),
    ('05_api.png', 'Local API prediction output'),
    ('06_live.png', 'Hosted API or dashboard'),
]
DIAGRAM = """
digraph ModelForge {
  graph [rankdir=LR, bgcolor=white, nodesep=0.55, ranksep=0.6, pad=0.15];
  node [shape=box, style="rounded,filled", color="#b9c8d7", fillcolor="#f2f6fa",
        fontname="Helvetica", fontcolor="#16263a", fontsize=13, margin="0.20,0.16"];
  edge [color="#62768c", arrowsize=0.75];
  Dashboard [label="Streamlit\nDashboard"];
  API [label="FastAPI\nJobs and inference"];
  State [label="Local SQLite\nand model cache"];
  Worker [label="Sequential CPU\nTraining worker"];
  DVC [label="DagsHub\nDVC storage"];
  MLflow [label="DagsHub\nMLflow registry"];
  Prometheus [label="Prometheus\nScrape and query"];
  Repo [label="GitHub\nPush or pull request"];
  CI [label="Actions\nLint, pytest, build"];
  GHCR [label="GHCR\nCommit-tagged images"];
  Dashboard -> API -> State -> Worker [dir=both];
  Worker -> DVC [dir=both];
  Worker -> MLflow [dir=both];
  Prometheus -> API;
  Dashboard -> Prometheus;
  Repo -> CI -> GHCR;
  {rank=same; Dashboard; Repo}
  {rank=same; API; CI}
  {rank=same; State; GHCR}
}
"""


def build(output: Path, evidence: Path, live_url: str | None):
    output.mkdir(parents=True, exist_ok=True)
    pdf = output / 'ModelForge_Deliverable_2.pdf'
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='EvidenceCaption', parent=styles['BodyText'], spaceAfter=8, textColor=colors.HexColor('#40566e')))
    team = yaml.safe_load((ROOT / 'configs/report.yaml').read_text())['team']
    story = []

    def paragraph(text, style='BodyText'):
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 8))

    def picture(path, height):
        width, pixels = ImageReader(str(path)).getSize()
        scale = min(480 / width, height / pixels)
        story.append(Image(str(path), width=width * scale, height=pixels * scale))
        story.append(Spacer(1, 8))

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
                  'trains a baseline and searches for neural network architectures on CPU. Validation macro F1 and '
                  'model size drive the recommendation, and held-out metrics support the model comparison.')
        paragraph('The local stack includes a Streamlit dashboard, a FastAPI inference service, a CPU training worker, '
                  'and Prometheus. MLflow records experiments and registry versions. Operators activate verified '
                  'models explicitly and can restore the prior version.')
        paragraph('Architecture', 'Heading2')
        picture(diagram, 285)
        paragraph('DVC links input revisions to training jobs. The registry supplies verified model versions. The API serves '
                  'a cached artifact and records monitoring aggregates. GitHub Actions verifies and publishes container images.')
        story.append(PageBreak())
        paragraph('Verification evidence', 'Heading1')
        for filename, caption in EVIDENCE:
            path = evidence / filename
            if path.exists():
                paragraph(caption, 'Heading3')
                picture(path, 275)
            else:
                paragraph(f'{caption} · Capture when available.', 'EvidenceCaption')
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
