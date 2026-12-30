import os
from datetime import datetime, timezone
from xml.sax.saxutils import escape as xml_esc

from PIL import Image as PILImage
from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#0f172a")
SLATE = colors.HexColor("#334155")
MUTED = colors.HexColor("#64748b")
BORDER = colors.HexColor("#cbd5e1")
BG_LIGHT = colors.HexColor("#f8fafc")
CYAN = colors.HexColor("#0891b2")
GREEN = colors.HexColor("#059669")
GREEN_BG = colors.HexColor("#ecfdf5")
AMBER = colors.HexColor("#d97706")
AMBER_BG = colors.HexColor("#fffbeb")
RED = colors.HexColor("#dc2626")


def _fit_image(path, max_w, max_h):
    if not path or not os.path.exists(path):
        return Paragraph("<i>Image unavailable</i>", ParagraphStyle("na", fontSize=8, textColor=MUTED))
    with PILImage.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / float(max(iw, 1)), max_h / float(max(ih, 1)))
    return RLImage(path, width=iw * scale, height=ih * scale)


def _fmt(val, suffix="", default="—"):
    if val is None or val == "":
        return default
    return f"{val}{suffix}"


def _build_spectrum_drawing(band_info, width_pt, height_pt=95):
    pts = (band_info or {}).get("spectral_profile") or []
    valid = [p for p in pts if p.get("mean_dn") is not None]
    if len(valid) < 2:
        return None
    d = Drawing(width_pt, height_pt)
    pad_l, pad_r, pad_t, pad_b = 34, 10, 12, 18
    pw = width_pt - pad_l - pad_r
    ph = height_pt - pad_t - pad_b

    d.add(Rect(pad_l, pad_b, pw, ph, fillColor=BG_LIGHT, strokeColor=BORDER, strokeWidth=0.6))
    vals = [float(p["mean_dn"]) for p in valid]
    vmin, vmax = min(vals), max(vals)
    span = max(vmax - vmin, 1e-3)
    n_max = max(len(pts) - 1, 1)

    poly = []
    sel_band = band_info.get("selected_band")
    sel_xy = None
    for p in valid:
        x = pad_l + (p["band"] / float(n_max)) * pw
        y = pad_b + ((float(p["mean_dn"]) - vmin) / span) * ph
        poly.extend([x, y])
        if p["band"] == sel_band:
            sel_xy = (x, y, p["mean_dn"], p.get("source_band", p["band"]))

    d.add(PolyLine(poly, strokeColor=colors.HexColor("#7c3aed"), strokeWidth=1.5))
    for i in range(0, len(poly), 2):
        d.add(Circle(poly[i], poly[i + 1], 1.8, fillColor=colors.HexColor("#7c3aed"), strokeColor=colors.white, strokeWidth=0.4))

    if sel_xy is not None:
        sx, sy, sval, ssrc = sel_xy
        d.add(Line(sx, pad_b, sx, pad_b + ph, strokeColor=CYAN, strokeWidth=0.8, strokeDashArray=[2, 2]))
        d.add(Circle(sx, sy, 3.2, fillColor=CYAN, strokeColor=colors.white, strokeWidth=0.8))
        d.add(String(pad_l + pw - 115, pad_b + ph + 3, f"Selected: Band {sel_band} (#{ssrc}, {sval:.0f} DN)", fontSize=6.8, fillColor=CYAN))

    d.add(String(2, pad_b + ph - 4, f"{vmax:.0f}", fontSize=6.5, fillColor=MUTED))
    d.add(String(2, pad_b, f"{vmin:.0f}", fontSize=6.5, fillColor=MUTED))
    d.add(String(pad_l, 4, "Band 0", fontSize=6.5, fillColor=MUTED))
    d.add(String(pad_l + pw - 30, 4, f"Band {n_max}", fontSize=6.5, fillColor=MUTED))
    d.add(String(pad_l, pad_b + ph + 3, "Mean DN Spectral Profile (sampled valid pixels)", fontSize=6.8, fillColor=SLATE))
    return d


def _draw_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(14 * mm, 12 * mm, A4[0] - 14 * mm, 12 * mm)
    canvas.setFont("Helvetica", 7.2)
    canvas.setFillColor(MUTED)
    canvas.drawString(14 * mm, 8.2 * mm, "ISRO Chandrayaan-2 Lunar Mapper • Source Data: ISRO PRADAN (ISSDC)")
    canvas.drawRightString(A4[0] - 14 * mm, 8.2 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_mission_report(
    output_pdf_path,
    *,
    state,
    landing,
    tex_path,
    hillshade_path,
    hazard_report_path,
    process_info=None,
):
    """Generate a compact, print-ready A4 PDF landing-site assessment report."""
    usable_w = A4[0] - 28 * mm
    doc = SimpleDocTemplate(
        output_pdf_path,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=16 * mm,
        title="Chandrayaan-2 Lunar Landing Site Assessment Report",
    )

    st_title = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=12.5, leading=15, textColor=colors.white)
    st_sub = ParagraphStyle("sub", fontName="Helvetica", fontSize=8.2, leading=11, textColor=colors.HexColor("#cbd5e1"))
    st_h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=9.6, leading=12.5, textColor=NAVY, spaceBefore=6, spaceAfter=2.5)
    st_body = ParagraphStyle("body", fontName="Helvetica", fontSize=7.8, leading=10.5, textColor=SLATE)
    st_cap = ParagraphStyle("cap", fontName="Helvetica-Bold", fontSize=7.2, leading=9.5, textColor=SLATE, alignment=1)
    st_kpi_lbl = ParagraphStyle("kl", fontName="Helvetica-Bold", fontSize=6.6, leading=8.5, textColor=MUTED, alignment=1)
    st_kpi_val = ParagraphStyle("kv", fontName="Helvetica-Bold", fontSize=12.5, leading=15, textColor=NAVY, alignment=1)

    t_stats = state.get("stats", {})
    meta = state.get("meta_summary", {})
    bounds = state.get("bounds") or {}
    l_sum = landing.get("summary", {})
    zones = landing.get("zones", [])
    is_metric = bool(t_stats.get("is_calibrated_metric"))
    instrument = t_stats.get("instrument") or meta.get("instrument") or "Unknown"
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    unit = "m" if is_metric else "m (rel)"

    story = []

    hdr_data = [[
        Paragraph("CHANDRAYAAN-2 — LUNAR LANDING SITE REPORT", st_title),
        Paragraph(
            f"<b>Instrument:</b> {xml_esc(str(instrument))}<br/>"
            f"<b>Generated:</b> {now_str}<br/>"
            f"<b>Run ID:</b> {xml_esc(str(state.get('run_id', '—')))}",
            ParagraphStyle("hr", parent=st_sub, alignment=2),
        ),
    ]]
    hdr = Table(hdr_data, colWidths=[usable_w * 0.68, usable_w * 0.32])
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LINEBELOW", (0, 0), (-1, -1), 2.0, CYAN),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 5))

    if is_metric:
        notice_txt = (
            f"<b>CALIBRATED METRIC ELEVATION ({xml_esc(str(t_stats.get('mode_label', '')))}):</b> "
            "Elevations and slopes are anchored to a supplied DTM. For operational mission certification, "
            "verify candidate zones against full-resolution stereo DTMs, boulder counts, and multi-epoch illumination ephemerides."
        )
        n_bg, n_bd = GREEN_BG, GREEN
    else:
        notice_txt = (
            "<b>PRELIMINARY SCREENING ONLY (Mode A — Estimated Relative Relief):</b> "
            "No calibrated DTM was supplied. Elevations and slopes are estimated from single-image Shape-from-Shading "
            "and must be treated as relative indicators rather than certified metric clearances. Attach a matching "
            "Chandrayaan-2 TMC-2 derived DTM (GeoTIFF) to enable Mode A + B calibrated metric fusion."
        )
        n_bg, n_bd = AMBER_BG, AMBER

    notice = Table([[Paragraph(notice_txt, ParagraphStyle("nt", parent=st_body, fontSize=7.4))]], colWidths=[usable_w])
    notice.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), n_bg),
        ("BOX", (0, 0), (-1, -1), 0.7, n_bd),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, n_bd),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(notice)
    story.append(Spacer(1, 5))

    verdict = str(l_sum.get("verdict", "—"))
    v_color = GREEN if verdict == "Favorable" else (AMBER if verdict in ("Selective", "Constrained") else RED)
    kpis = [
        ("SITE VERDICT", verdict, v_color),
        ("SAFE AREA", f"{l_sum.get('safe_pct', 0):.1f}%", GREEN),
        ("MARGINAL AREA", f"{l_sum.get('marginal_pct', 0):.1f}%", AMBER),
        ("HAZARD AREA", f"{l_sum.get('hazard_pct', 0):.1f}%", RED),
        ("RANK #1 SCORE", f"{l_sum.get('best_score', 0):.1f} / 100", NAVY),
    ]
    kpi_labels = [Paragraph(lbl, st_kpi_lbl) for lbl, _, _ in kpis]
    kpi_vals = [Paragraph(xml_esc(val), ParagraphStyle(f"kv{i}", parent=st_kpi_val, textColor=col)) for i, (_, val, col) in enumerate(kpis)]
    kpi_tbl = Table([kpi_labels, kpi_vals], colWidths=[usable_w / 5.0] * 5)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 4),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
    ]))
    story.append(kpi_tbl)

    story.append(Paragraph("1. Surface Imagery, Relief Hillshade &amp; Hazard Classification", st_h2))
    col_w = (usable_w - 6 * mm) / 3.0
    max_h = 46 * mm
    map_tbl = Table(
        [
            [
                _fit_image(tex_path, col_w, max_h),
                "",
                _fit_image(hillshade_path, col_w, max_h),
                "",
                _fit_image(hazard_report_path, col_w, max_h),
            ],
            [
                Paragraph("Photometrically Corrected", st_cap),
                "",
                Paragraph("Reconstructed Hillshade", st_cap),
                "",
                Paragraph("Landing Hazard &amp; Ranked Zones", st_cap),
            ],
        ],
        colWidths=[col_w, 3 * mm, col_w, 3 * mm, col_w],
    )
    map_tbl.setStyle(TableStyle([
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, 0), "MIDDLE"),
        ("BOX", (0, 0), (0, 0), 0.6, BORDER),
        ("BOX", (2, 0), (2, 0), 0.6, BORDER),
        ("BOX", (4, 0), (4, 0), 0.6, BORDER),
        ("BACKGROUND", (0, 0), (0, 0), NAVY),
        ("BACKGROUND", (2, 0), (2, 0), NAVY),
        ("BACKGROUND", (4, 0), (4, 0), NAVY),
        ("TOPPADDING", (0, 0), (-1, 0), 2),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 3),
    ]))
    story.append(map_tbl)
    th = l_sum.get("thresholds", {})
    story.append(Paragraph(
        f"<font color='#059669'><b>[Safe]</b></font> &lt;= {th.get('safe_slope_deg', 8)}°, score &gt;= 70 &nbsp;|&nbsp; "
        f"<font color='#d97706'><b>[Marginal]</b></font> {th.get('safe_slope_deg', 8)}°-{th.get('max_slope_deg', 12)}° &nbsp;|&nbsp; "
        f"<font color='#dc2626'><b>[Hazard]</b></font> &gt; {th.get('max_slope_deg', 12)}° or shadow &nbsp;|&nbsp; "
        f"<font color='#0891b2'><b>(1-5)</b></font> Ranked centers + safe radius",
        ParagraphStyle("leg", parent=st_body, fontSize=6.8, leading=9.5, alignment=1, spaceBefore=2, spaceAfter=4),
    ))

    story.append(Paragraph("2. Sensor Telemetry &amp; Topographic Summary", st_h2))
    orig_shape = meta.get("original_shape") or [0, 0]
    p_tel = (process_info or {}).get("telemetry") or {}
    p_phot = p_tel.get("photometry") or {}
    p_ver = (process_info or {}).get("verification")

    bounds_str = "—"
    if all(k in bounds for k in ("north", "south", "west", "east")):
        bounds_str = f"{bounds['south']:.4f}°..{bounds['north']:.4f}°N, {bounds['west']:.4f}°..{bounds['east']:.4f}°E"

    left_rows = [
        ["Telemetry Field", "Value"],
        ["Instrument / Type", f"{instrument} ({'3D Cube' if meta.get('is_3d') else '2D'})"],
        ["Native Resolution", _fmt(meta.get("pixel_resolution"), " m/px")],
        ["Original Shape", f"{orig_shape[0]} × {orig_shape[1]} px"],
        ["PDS4 Data Type", str(meta.get("pds_data_type", "—"))],
        ["Footprint (m)", f"{state.get('physical_width_m', '—')} × {state.get('physical_height_m', '—')} m"],
        ["Bounds", bounds_str],
        ["Solar Incidence", f"{_fmt(t_stats.get('incidence_deg'), '°')} ({t_stats.get('incidence_source', '—')})"],
        ["Solar Azimuth", f"{_fmt(t_stats.get('azimuth_deg'), '°')} ({t_stats.get('azimuth_source', '—')})"],
        ["Photometry Gain", f"{_fmt(p_phot.get('radiance_gain'), '×')} ({p_phot.get('method', 'lunar_lambert')})"],
    ]
    if p_ver:
        ir = round(float(p_ver.get("inlier_ratio", 0)) * 100.0, 1)
        left_rows.append(["SIFT Check (synth)", f"{p_ver.get('inliers')}/{p_ver.get('good_matches')} ({ir}%), RMSE {_fmt(p_ver.get('rmse_px'), ' px')}"])

    right_rows = [
        ["Topography Metric", "Value"],
        ["Reconstruction Mode", str(t_stats.get("mode", "sfs")).upper()],
        ["Mesh Grid / GSD", f"{state.get('width')}×{state.get('height')} ({_fmt(t_stats.get('pixel_size_m'), ' m/px')})"],
        ["Elevation Relief", f"{_fmt(t_stats.get('elevation_relief_m'))} {unit}"],
        ["Elevation Range", f"{_fmt(t_stats.get('elevation_min_m'))} .. {_fmt(t_stats.get('elevation_max_m'))} {unit}"],
        ["Slope (Mean / P95)", f"{_fmt(t_stats.get('slope_mean_deg'), '°')} / {_fmt(t_stats.get('slope_p95_deg'), '°')}"],
        ["Slope (Max)", _fmt(t_stats.get("slope_max_deg"), "°")],
        ["Roughness (Mean / P95)", f"{_fmt(l_sum.get('mean_rough_m'), ' m')} / {_fmt(l_sum.get('p95_rough_m'), ' m')}"],
        ["Shadow Fraction", _fmt(l_sum.get("shadow_pct"), "%")],
        ["Shading Corr. (r)", _fmt(t_stats.get("shading_corr_final"))],
    ]
    if t_stats.get("dtm_alignment"):
        right_rows.append(["DTM Alignment", f"{t_stats['dtm_alignment']} (RMSE {_fmt(t_stats.get('dtm_residual_rmse_m'), ' m')})"])

    while len(left_rows) < len(right_rows):
        left_rows.append(["", ""])
    while len(right_rows) < len(left_rows):
        right_rows.append(["", ""])

    half_w = (usable_w - 4 * mm) / 2.0
    sub_style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (1, 1), (1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.0),
        ("TEXTCOLOR", (0, 1), (-1, -1), SLATE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
        ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 2.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
    ])
    tl = Table(left_rows, colWidths=[half_w * 0.43, half_w * 0.57])
    tr = Table(right_rows, colWidths=[half_w * 0.45, half_w * 0.55])
    tl.setStyle(sub_style)
    tr.setStyle(sub_style)
    pair = Table([[tl, "", tr]], colWidths=[half_w, 4 * mm, half_w])
    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(pair)

    z_block = [Paragraph("3. Ranked Candidate Landing Zones (by score x clearance)", st_h2)]
    if not zones:
        z_block.append(Paragraph(
            "No contiguous safe landing zones met the configured slope and illumination criteria inside this footprint.",
            st_body,
        ))
    else:
        z_rows = [[
            "Rank", "Latitude (°N)", "Longitude (°E)", "Score",
            "Safe Radius", "Mean / Max Slope", "Roughness", f"Elevation ({unit})",
        ]]
        for z in zones:
            z_rows.append([
                f"#{z['rank']} ({z['name']})",
                f"{z['latitude']:.5f}°",
                f"{z['longitude']:.5f}°",
                f"{z['score']:.1f}",
                f"{z['safe_radius_m']:.1f} m",
                f"{z['mean_slope_deg']:.1f}° / {z['max_slope_deg']:.1f}°",
                f"{z['mean_rough_m']:.2f} m",
                f"{z['elevation_m']:.2f}",
            ])
        cw = [usable_w * f for f in (0.13, 0.13, 0.13, 0.08, 0.12, 0.16, 0.11, 0.14)]
        zt = Table(z_rows, colWidths=cw)
        zt.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.2),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("TEXTCOLOR", (0, 1), (-1, -1), SLATE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, BG_LIGHT]),
            ("BOX", (0, 0), (-1, -1), 0.5, BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.3, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        z_block.append(zt)
    story.append(KeepTogether(z_block))

    band_info = (process_info or {}).get("band_info")
    if band_info and band_info.get("spectral_profile"):
        drawing = _build_spectrum_drawing(band_info, usable_w)
        if drawing is not None:
            story.append(KeepTogether([
                Paragraph("4. IIRS Hyperspectral Profile", st_h2),
                drawing,
            ]))
            notes_num = 5
        else:
            notes_num = 4
    else:
        notes_num = 4

    all_warnings = []
    for w_msg in (state.get("warnings") or []) + ((process_info or {}).get("warnings") or []):
        if w_msg and w_msg not in all_warnings:
            all_warnings.append(w_msg)

    m_block = [
        Paragraph(f"{notes_num}. Methodology &amp; Processing Notes", st_h2),
        Paragraph(
            f"Suitability combines local slope (55%, safe &lt;= {th.get('safe_slope_deg', 8)}°, hazard &gt; {th.get('max_slope_deg', 12)}°, "
            "modeled on Chandrayaan-3 Vikram lander touchdown limits), 5×5 elevation roughness plus high-pass optical texture "
            f"(25%, reference {th.get('rough_ref_m', 0.35)} m), and deep-shadow proximity (20%). Candidate centers are chosen at "
            "local maxima of score × sqrt(distance to nearest hazard) inside the surveyed footprint to maximize clearance from crater walls, shadows, and tile edges.",
            st_body,
        ),
    ]
    if all_warnings:
        m_block.append(Spacer(1, 3))
        m_block.append(Paragraph(
            "<b>Pipeline Warnings:</b><br/>" + "<br/>".join(f"• {xml_esc(str(w))}" for w in all_warnings),
            ParagraphStyle("warn", parent=st_body, fontSize=7.2, textColor=AMBER),
        ))
    story.append(KeepTogether(m_block))

    story.append(Spacer(1, 4))
    story.append(HRFlowable(width="100%", thickness=0.4, color=BORDER))
    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
