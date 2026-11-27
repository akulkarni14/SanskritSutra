"""Generate a public, artificial ASCII fixture for PDF workflow testing."""
from reportlab.pdfgen import canvas
from app.config import DATA

if __name__ == "__main__":
    path = DATA / "samples/text-fixture.pdf"
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(path))
    pdf.setTitle("Crosslingual extraction test fixture - not a source edition")
    pdf.drawString(50, 750, "citta")
    pdf.drawString(50, 720, "Artificial extraction fixture. Not a source edition or translation.")
    pdf.showPage()
    pdf.save()
    print(path.relative_to(DATA.parent))
