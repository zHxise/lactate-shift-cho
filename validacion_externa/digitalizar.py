"""Extracts the lactate curves from the articles of the external validation.

Generates validacion_externa/curvas.csv, the input file of comparar.py. Detailed
method and limitations in DIGITALIZACION.md.

Requires the PDFs in validacion_externa/fuentes/ (they are not in git because of
copyright; README.txt says where to download them) and PyMuPDF:

    pip install pymupdf
    python validacion_externa/digitalizar.py

Three types of extraction, from most to least exact:

- Lularevic 2019, Fig. 4.4: the figure is vector graphics. Each marker is a PDF
  object with exact coordinates, so there is nothing to "read by eye".
- Becker 2019, Fig. 2D: image. The filled markers (black circles of NOB, red
  squares of COP) are located automatically by colour and shape.
- Becker 2019 (REF, hollow triangles) and Yin 2025, Fig. 2d: manual reading on
  the enlarged figure, because the markers overlap with the error bars and with
  each other. The values are written below; the control figure allows them to be
  checked by eye.

With --control it also saves in fuentes/ figures that draw the extracted points
over the original figure (requires matplotlib). They stay in fuentes/ because
they contain the article's figure.

Developed by Arturo Rodriguez.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
FUENTES = AQUI / "fuentes"


def _pymupdf():
    try:
        import pymupdf
    except ImportError:
        sys.exit("PyMuPDF is missing: pip install pymupdf")
    return pymupdf


def _recta(pos, val):
    """Linear fit value = a*pos + b from the tick marks of an axis."""
    a, b = np.polyfit(np.asarray(pos, float), np.asarray(val, float), 1)
    return lambda p: a * np.asarray(p, float) + b


# ---------------------------------------------------------------------------
# Lularevic 2019 (EngD thesis, UCL), Figure 4.4, printed page 110
# ---------------------------------------------------------------------------

def _pagina_fig44(doc):
    # The text "Figure 4.4 A)" also appears in the list of figures; the correct page
    # is the one that also contains the vector strokes of the plot.
    for p in doc:
        if "Figure 4.4 A)" in p.get_text() and len(p.get_drawings()) > 300:
            return p
    sys.exit("Figure 4.4 not found in lularevic2019.pdf")


def _eje_x(palabras, y_min, y_max, x_min, x_max):
    """Calibrates the time axis with the centres of its numbers."""
    marcas = [((w[0] + w[2]) / 2, float(w[4])) for w in palabras
              if y_min <= w[1] <= y_max and x_min <= w[0] <= x_max and w[4].isdigit()]
    return _recta([m[0] for m in marcas], [m[1] for m in marcas])


def _eje_y(palabras, lineas, x_min, x_max, y_min, y_max):
    """Calibrates the lactate axis.

    The slope comes from the centres of the axis numbers; zero is anchored on the
    line of the horizontal axis, which is exact (the vertical centre of a number sits
    a few tenths of a point above its tick).
    """
    marcas = [((w[1] + w[3]) / 2, float(w[4])) for w in palabras
              if x_min <= w[0] <= x_max and y_min <= w[1] <= y_max and w[4].isdigit()]
    pendiente = np.polyfit([m[0] for m in marcas], [m[1] for m in marcas], 1)[0]
    base = max(y for y in lineas if y_min <= y <= y_max + 10)   # x axis line
    return lambda y: pendiente * (np.asarray(y, float) - base)


def _es_leyenda(cx, cy, palabras):
    # A legend symbol has its text label just to the right.
    return any(abs((w[1] + w[3]) / 2 - cy) < 3 and 0 < w[0] - cx < 12
               and any(ch.isalpha() for ch in w[4])
               for w in palabras)


def _centro(dibujo):
    r = dibujo["rect"]
    tipos = "".join(it[0] for it in dibujo["items"])
    if tipos == "lll":
        # Triangle: the datum is at the centroid (verified: the triangles with lactate 0
        # fall exactly on the axis with this rule).
        vertices = {(round(p.x, 3), round(p.y, 3)) for it in dibujo["items"] for p in it[1:3]}
        v = np.array(sorted(vertices))
        return float(v[:, 0].mean()), float(v[:, 1].mean())
    return (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2


def _marcadores(dibujos, palabras, color, tipos, zona):
    x0, y0, x1, y1 = zona
    pts = []
    for d in dibujos:
        f = d.get("fill")
        if f is None or tuple(round(c, 2) for c in f) != color:
            continue
        if "".join(it[0] for it in d["items"]) != tipos or d["rect"].width > 6:
            continue
        cx, cy = _centro(d)
        if x0 <= cx <= x1 and y0 <= cy <= y1 and not _es_leyenda(cx, cy, palabras):
            pts.append((cx, cy))
    return sorted(pts)


def lularevic() -> list[dict]:
    fitz = _pymupdf()
    pag = _pagina_fig44(fitz.open(FUENTES / "lularevic2019.pdf"))
    palabras = pag.get_text("words")
    dibujos = pag.get_drawings()
    lineas_h = [d["rect"].y0 for d in dibujos
                if d.get("color") == (0.0, 0.0, 0.0) and d["rect"].height < 0.01
                and d["rect"].width > 150]

    paneles = {
        # panel: (data area, x calibration, y calibration, series)
        "B": ((322, 130, 493, 256),
              _eje_x(palabras, 255, 258, 330, 480),
              _eje_y(palabras, lineas_h, 310, 318, 128, 254),
              {"CY01": ((0.94, 0.25, 0.25), "cccc")}),          # red circles
        "D": ((322, 280, 493, 406),
              _eje_x(palabras, 405, 408, 330, 480),
              _eje_y(palabras, lineas_h, 310, 318, 290, 404),
              {"3C12": ((0.0, 0.0, 0.0), "re"),                   # black squares
               "R33A": ((0.5, 0.5, 0.5), "lll"),                  # grey triangles
               "EB7": ((0.75, 0.75, 0.75), "llll")}),             # light grey diamonds
    }
    filas = []
    for panel, (zona, a_horas, a_mM, series) in paneles.items():
        for curva, (color, tipos) in series.items():
            pts = _marcadores(dibujos, palabras, color, tipos, zona)
            for cx, cy in pts:
                # max(.., 0): the calibration by number centres leaves the first sample at
                # -0.1 h; it is time 0.
                h, mM = max(float(a_horas(cx)), 0.0), float(a_mM(cy))
                filas.append({"articulo": "lularevic2019", "curva": curva,
                              "dia": round(h / 24, 3), "lactato": round(max(mM, 0.0), 2),
                              "empieza_en_cero": "si", "_horas": h, "_panel": panel,
                              "_px": (cx, cy), "_metodo": "vectorial"})
    return filas


# ---------------------------------------------------------------------------
# Becker et al. 2019, Front. Bioeng. Biotechnol. 7:76, Figure 2D
# ---------------------------------------------------------------------------

def _imagen_becker():
    fitz = _pymupdf()
    doc = fitz.open(FUENTES / "becker2019.pdf")
    for p in doc:
        for im in p.get_images(full=True):
            if (im[2], im[3]) == (2008, 1242):          # the whole Figure 2
                pix = fitz.Pixmap(doc, im[0])
                a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                return a[621:, 1004:, :3].astype(int)   # lower right quadrant = panel D
    sys.exit("Figure 2 not found in becker2019.pdf")


def _centros_etiquetas(mascara, eje):
    """Centres of the groups of dark pixels (the numbers of an axis)."""
    perfil = mascara.any(axis=1 if eje == "y" else 0)
    lab, n = ndi.label(ndi.binary_closing(perfil, np.ones(13)))
    return [float(np.mean(np.where(lab == k)[0])) for k in range(1, n + 1)]


def _calibrar_becker(img):
    oscuro = img.max(axis=2) < 128
    # y axis numbers (120 top ... 0 bottom), to the left of the axis
    cy = _centros_etiquetas(oscuro[20:520, 80:152], "y")
    a_mM = _recta(np.array(cy) + 20, [120, 100, 80, 60, 40, 20, 0])
    # x axis numbers (0, 72, ..., 360 h), below the axis
    cx = _centros_etiquetas(oscuro[505:545, 140:], "x")
    a_horas = _recta(np.array(cx) + 140, [0, 72, 144, 216, 288, 360])
    return a_horas, a_mM


def _manchas(mascara, estructura, area_min):
    abierta = ndi.binary_opening(mascara, structure=estructura)
    lab, n = ndi.label(abierta)
    out = []
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        area = int((lab[sl] == k).sum())
        if area >= area_min:
            cy, cx = ndi.center_of_mass(lab == k)
            out.append((float(cx), float(cy), area))
    return sorted(out)


def _disco(d):
    r = d // 2
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


# REF: manual reading (hollow triangles, almost always overlapping COP or the
# error bars). Hours and mmol/L, centre of the triangle. Before 142 h the
# triangles are under the NOB and COP markers; at 166 h, under COP. 285 h and
# 311 h: the triangle is partly covered by the COP square and was located by its
# visible base.
BECKER_REF = [(142, 36.6), (154, 42.8), (178, 43.6), (190, 52.9), (202, 52.9),
              (214, 57.7), (225, 62.0), (238, 62.3), (250, 69.5), (262, 69.6),
              (273, 77.0), (285, 83.9), (296, 88.7), (311, 91.5)]


def becker() -> list[dict]:
    img = _imagen_becker()
    a_horas, a_mM = _calibrar_becker(img)
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    datos = np.zeros(r.shape, bool)
    datos[48:494, 140:970] = True          # inside the axes
    datos[:170, :330] = False              # legend out

    series = {
        # NOB: filled black circles. Opening with a 13 px disc erases lines, error bars
        # and text, and leaves only the circles (~17 px).
        "NOB": (_manchas((r < 90) & (g < 90) & (b < 90) & datos, _disco(13), 150), "automatico"),
        # COP: red squares. Only those seen complete or almost complete are accepted
        # (area >= 75% of an isolated 16x16 square); those that NOB partly covers (before
        # 142 h) are omitted instead of estimated.
        "COP": (_manchas((r > 180) & (g < 90) & (b < 90) & datos, np.ones((7, 7)), 192), "automatico"),
    }
    filas = []
    for curva, (pts, metodo) in series.items():
        for cx, cy, _ in pts:
            h = float(a_horas(cx))
            filas.append({"articulo": "becker2019", "curva": curva, "dia": round(h / 24, 3),
                          "lactato": round(float(a_mM(cy)), 2), "empieza_en_cero": "si",
                          "_horas": h, "_px": (cx, cy), "_metodo": metodo})
    for h, mM in BECKER_REF:
        filas.append({"articulo": "becker2019", "curva": "REF", "dia": round(h / 24, 3),
                      "lactato": mM, "empieza_en_cero": "si", "_horas": float(h),
                      "_metodo": "manual"})
    return filas


# ---------------------------------------------------------------------------
# Yin et al. 2025, Cytotechnology 77:145, Figure 2d
# ---------------------------------------------------------------------------

# Manual reading, g/L, days 0-14, centre of the marker (mean of n = 3). Up to
# day 7 the two conditions are the same process (the sparger change happens on day
# 7) and their markers overlap: the same value is assigned to both.
_YIN_COMUN = [0.30, 0.97, 2.05, 2.25, 2.43, 2.68, 2.97, 3.13]
YIN = {
    "vvm_bajo": _YIN_COMUN + [4.16, 4.69, 5.58, 5.40, 5.36, 5.60, 5.90],   # hollow circles
    "vvm_alto": _YIN_COMUN + [3.40, 3.82, 4.03, 3.86, 3.57, 3.10, 2.74],   # triangles
}


def yin() -> list[dict]:
    return [{"articulo": "yin2025", "curva": c, "dia": float(d), "lactato": v,
             "empieza_en_cero": "si", "_horas": 24.0 * d, "_metodo": "manual"}
            for c, vals in YIN.items() for d, v in enumerate(vals)]


def _imagen_yin():
    fitz = _pymupdf()
    doc = fitz.open(FUENTES / "yin2025.pdf")
    for p in doc:
        for im in p.get_images(full=True):
            if (im[2], im[3]) == (2032, 1125):          # the whole Figure 2
                pix = fitz.Pixmap(doc, im[0])
                a = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
                a = a[562:1125, 0:677]                   # panel d
                return np.repeat(a[:, :, :1], 3, axis=2) if a.shape[2] == 1 else a[:, :, :3]
    sys.exit("Figure 2 not found in yin2025.pdf")


# ---------------------------------------------------------------------------
# Control figures
# ---------------------------------------------------------------------------

def figuras_control(filas: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fitz = _pymupdf()
    colores = {"NOB": "cyan", "COP": "lime", "REF": "magenta", "CY01": "cyan",
               "3C12": "orange", "R33A": "lime", "EB7": "magenta",
               "vvm_bajo": "orange", "vvm_alto": "cyan"}

    def dibujar(fondo, puntos, nombre, titulo):
        fig, ax = plt.subplots(figsize=(10, 6.5))
        ax.imshow(fondo, cmap="gray" if fondo.ndim == 2 else None)
        for curva, (xs, ys) in puntos.items():
            ax.scatter(xs, ys, s=70, facecolors="none", edgecolors=colores[curva],
                       linewidths=1.6, label=curva)
        # outside the plot, so that it does not cover any point
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
        ax.set_title(titulo)
        ax.axis("off")
        fig.savefig(FUENTES / nombre, dpi=130, bbox_inches="tight")
        plt.close(fig)
        print(f"  control: fuentes/{nombre}")

    # Lularevic: the page is rendered at 4x and the exact coordinates are drawn
    pag = _pagina_fig44(fitz.open(FUENTES / "lularevic2019.pdf"))
    z = 4
    pix = pag.get_pixmap(matrix=fitz.Matrix(z, z), clip=fitz.Rect(300, 125, 520, 430))
    fondo = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    pts = {}
    for f in filas:
        if f["articulo"] == "lularevic2019":
            xs, ys = pts.setdefault(f["curva"], ([], []))
            xs.append((f["_px"][0] - 300) * z)
            ys.append((f["_px"][1] - 125) * z)
    dibujar(fondo, pts, "control_lularevic2019.png", "Lularevic 2019, Fig. 4.4 B and D")

    # Becker: automatic points at their pixel; REF, converted with the calibration
    img = _imagen_becker()
    a_horas, a_mM = _calibrar_becker(img)
    malla = np.linspace(0, img.shape[1], 2000), np.linspace(0, img.shape[0], 2000)
    h_de_px, mM_de_px = a_horas(malla[0]), a_mM(malla[1])
    pts = {}
    for f in filas:
        if f["articulo"] == "becker2019":
            xs, ys = pts.setdefault(f["curva"], ([], []))
            xs.append(np.interp(f["_horas"], h_de_px, malla[0]))
            ys.append(np.interp(f["lactato"], mM_de_px[::-1], malla[1][::-1]))
    dibujar(img.astype(np.uint8), pts, "control_becker2019.png", "Becker 2019, Fig. 2D")

    # Yin: calibrated with the tick marks of the panel d axes (in crop pixels)
    img = _imagen_yin()
    px_x = _recta([0, 14], [139.0, 627.5])        # day -> x pixel (ticks 0 and 14)
    px_y = _recta([0, 8], [419.5, 9.0])           # g/L -> y pixel (ticks 0 and 8)
    pts = {}
    for f in filas:
        if f["articulo"] == "yin2025":
            xs, ys = pts.setdefault(f["curva"], ([], []))
            xs.append(float(px_x(f["dia"])))
            ys.append(float(px_y(f["lactato"])))
    dibujar(img, pts, "control_yin2025.png", "Yin 2025, Fig. 2d")


def main() -> None:
    faltan = [n for n in ("becker2019.pdf", "lularevic2019.pdf", "yin2025.pdf")
              if not (FUENTES / n).exists()]
    if faltan:
        sys.exit(f"Missing in {FUENTES}: {', '.join(faltan)}. See fuentes/README.txt.")
    filas = becker() + yin() + lularevic()
    t = pd.DataFrame(filas)
    publicas = ["articulo", "curva", "dia", "lactato", "empieza_en_cero"]
    t[publicas].to_csv(AQUI / "curvas.csv", index=False)

    resumen = (t.groupby(["articulo", "curva"], sort=False)
               .agg(puntos=("dia", "size"), metodo=("_metodo", "first"),
                    primera_h=("_horas", "min"), ultima_h=("_horas", "max")))
    print(resumen.round(1).to_string())
    print(f"\n{len(t)} points in {len(resumen)} curves -> {AQUI / 'curvas.csv'}")
    if "--control" in sys.argv:
        figuras_control(filas)


if __name__ == "__main__":
    main()
