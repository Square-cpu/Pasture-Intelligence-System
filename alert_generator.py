"""
alert_generator.py
------------------
Converts spatial predictions into human-readable alerts.
Add this file to your project and call it from run_prediction.py.

Output formats:
  - SMS     (~140 chars per camp, for feature phones)
  - Radio   (spoken script, ~2 minutes)
  - JSON    (structured, for NGO/UN system integration)
  - Print   (for physical community boards)
"""

import numpy as np
from datetime import date


# Cardinal direction from (delta_lon, delta_lat)
def _to_cardinal(delta_lon, delta_lat):
    angle = np.degrees(np.arctan2(delta_lat, delta_lon))
    directions = [
        (112.5,  "East"),
        ( 67.5,  "North-East"),
        ( 22.5,  "North"),
        (-22.5,  "North"),
        (-67.5,  "North-West"),
        (-112.5, "West"),
        (-157.5, "South-West"),
        ( 157.5, "South"),
        ( 180.1, "South-East"),   # catch-all for remaining sector
    ]
    # Walk from most-positive angle downward
    for threshold, name in sorted(directions, key=lambda x: x[0], reverse=True):
        if angle >= threshold:
            return name
    return "South-East"


def generate_alerts(kraals, predictions, cost_surface, forecast_date=None):
    """
    Build alert messages from pipeline outputs.

    Args:
        kraals       : list of dicts with 'lon', 'lat', 'confidence'
        predictions  : dict from predict_movements_for_all_kraals
        cost_surface : GeoMovementCostSurface (for conflict/water layers)
        forecast_date: datetime.date (defaults to today)

    Returns:
        dict with keys: 'sms', 'radio', 'print', 'structured', 'json_ready'
    """
    if forecast_date is None:
        forecast_date = date.today()

    date_str = forecast_date.strftime("%B %d, %Y")
    structured = []

    for kraal_id, pred in predictions.items():
        kraal = pred["kraal"]
        paths = pred.get("paths", [])

        if not paths:
            continue

        # Best path = highest probability path
        best_path, best_prob = sorted(paths, key=lambda x: x[1], reverse=True)[0]

        if len(best_path) < 2:
            continue

        start_lon, start_lat = best_path[0]
        end_lon,   end_lat   = best_path[-1]

        delta_lon = end_lon - start_lon
        delta_lat = end_lat - start_lat

        direction = _to_cardinal(delta_lon, delta_lat)

        # Approximate distance (degrees → km at ~111 km/degree)
        dist_km = round(
            np.sqrt((delta_lon * 111 * np.cos(np.radians(start_lat)))**2 +
                    (delta_lat * 111)**2)
        )

        # Risk score at destination from cost surface
        dest_gy, dest_gx = cost_surface.latlon_to_grid(end_lon, end_lat)
        conflict_val = float(cost_surface.conflict_layer[dest_gy, dest_gx])
        water_val    = float(cost_surface.water_layer[dest_gy, dest_gx])

        if conflict_val > 0.6:
            risk = "HIGH"
        elif conflict_val > 0.3:
            risk = "MODERATE"
        else:
            risk = "LOW"

        if water_val < 0.4:
            water_status = "Water available near destination"
        elif water_val < 0.8:
            water_status = "Limited water near destination"
        else:
            water_status = "Scarce water near destination — plan carefully"

        structured.append({
            "camp_id":       int(kraal_id) + 1,
            "location":      {"lon": round(start_lon, 4), "lat": round(start_lat, 4)},
            "destination":   {"lon": round(end_lon,   4), "lat": round(end_lat,   4)},
            "direction":     direction,
            "distance_km":   dist_km,
            "probability":   round(best_prob, 2),
            "conflict_risk": risk,
            "water_status":  water_status,
            "confidence":    round(kraal["confidence"], 2),
        })

    # ── SMS FORMAT (~140 chars per camp) ──────────────────────────────────
    sms_parts = [f"PASTORAL ALERT {date_str}"]
    for s in structured:
        sms_parts.append(
            f"Camp {s['camp_id']} → {s['direction']} ~{s['distance_km']}km. "
            f"Risk:{s['conflict_risk']}. {s['water_status'][:30]}."
        )
    sms_parts.append("Reply STOP to unsubscribe.")
    sms_text = "\n---\n".join(sms_parts)

    # ── RADIO SCRIPT (spoken, ~90 seconds) ────────────────────────────────
    radio_lines = [
        f"Good morning. This is your weekly pastoral movement advisory for {date_str}.",
        f"This message is based on satellite images analysed by the early warning system.",
        f"We have identified {len(structured)} active cattle camp{'s' if len(structured)!=1 else ''}.",
    ]
    for s in structured:
        radio_lines.append(
            f"Camp {s['camp_id']}: Cattle located near longitude {s['location']['lon']}, "
            f"latitude {s['location']['lat']}. "
            f"Our analysis shows this group is likely to move toward the {s['direction']} "
            f"over the next two weeks, travelling approximately {s['distance_km']} kilometres. "
            f"Conflict risk at the destination is {s['conflict_risk'].lower()}. "
            f"{s['water_status']}."
        )
    radio_lines += [
        "If your community plans to use a shared corridor in the coming weeks, "
        "please contact your local peace committee before you travel.",
        "This advisory will be updated in seven days. "
        "Thank you and safe travels.",
    ]
    radio_text = " ".join(radio_lines)

    # ── PRINT FORMAT (physical notice board) ──────────────────────────────
    print_lines = [
        "=" * 50,
        f"CATTLE MOVEMENT ADVISORY — {date_str}",
        "=" * 50,
        "",
    ]
    for s in structured:
        print_lines += [
            f"CAMP {s['camp_id']}",
            f"  Current location : {s['location']['lat']}°N  {s['location']['lon']}°E",
            f"  Likely moving    : {s['direction']}  (~{s['distance_km']} km)",
            f"  Water at dest.   : {s['water_status']}",
            f"  Conflict risk    : {s['conflict_risk']}",
            "",
        ]
    print_lines += [
        "-" * 50,
        "Contact your peace committee before using shared",
        "corridors. Next update in 7 days.",
        "=" * 50,
    ]
    print_text = "\n".join(print_lines)

    return {
        "sms":        sms_text,
        "radio":      radio_text,
        "print":      print_text,
        "structured": structured,
        # Ready to POST to Radio Miraya / FAO / OCHA APIs
        "json_ready": {
            "date":       date_str,
            "num_camps":  len(structured),
            "camps":      structured,
            "source":     "AI-based satellite analysis (Sentinel-1 + Sentinel-2)",
        },
    }


def save_alerts(alerts, out_dir):
    """
    Save all alert formats to output directory.
    Call this from run_prediction.py after export_results().
    """
    import json
    from pathlib import Path

    out_dir = Path(out_dir)

    (out_dir / "sms_alert.txt").write_text(alerts["sms"],   encoding="utf-8")
    (out_dir / "radio_script.txt").write_text(alerts["radio"], encoding="utf-8")
    (out_dir / "print_notice.txt").write_text(alerts["print"], encoding="utf-8")

    with open(out_dir / "alert_structured.json", "w") as f:
        json.dump(alerts["json_ready"], f, indent=2)

    print("  ✓ SMS alert      → sms_alert.txt")
    print("  ✓ Radio script   → radio_script.txt")
    print("  ✓ Print notice   → print_notice.txt")
    print("  ✓ Structured API → alert_structured.json")
