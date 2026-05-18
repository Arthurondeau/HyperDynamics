"""
Plot the average spatial composition of TWO teams during ONE half of a match,
each colored by its own HMM-derived latent groups (S argmax), with directional
flow arrows between groups whose magnitude is proportional to each team's T.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle, Arc, Wedge
from matplotlib.patheffects import withStroke, SimplePatchShadow, Normal
import matplotlib.lines as mlines
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle, Arc
import os





 
# ──────────────────────────────────────────────────────────────────────────
def _draw_pitch(ax, line_color="#e8e8e8", lw=2.0):
    PX, PY = 120, 80
    # Pitch background gradient (vertical, subtle)
    grad = np.linspace(0.0, 1.0, 256).reshape(-1, 1)
    ax.imshow(grad, extent=(-3, PX + 3, -3, PY + 3), aspect="auto",
              cmap=plt.get_cmap("Greens"), vmin=-0.4, vmax=1.6,
              alpha=0.95, zorder=0, origin="lower")
    # Stripes for a real pitch feel (alternating brightness bands)
    for i in range(0, 12):
        x0 = i * 10
        if i % 2 == 0:
            ax.add_patch(Rectangle((x0, 0), 10, PY,
                                   facecolor="white", alpha=0.04,
                                   edgecolor="none", zorder=0))
 
    ax.add_patch(Rectangle((0, 0), PX, PY, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.plot([PX/2, PX/2], [0, PY], color=line_color, lw=lw, zorder=1)
    ax.add_patch(Circle((PX/2, PY/2), 9.15, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.add_patch(Circle((PX/2, PY/2), 0.5, color=line_color, zorder=1))
    # Boxes
    ax.add_patch(Rectangle((0, (PY-40.32)/2), 16.5, 40.32, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.add_patch(Rectangle((0, (PY-18.32)/2), 5.5, 18.32, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.add_patch(Circle((11, PY/2), 0.5, color=line_color, zorder=1))
    ax.add_patch(Rectangle((PX-16.5, (PY-40.32)/2), 16.5, 40.32, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.add_patch(Rectangle((PX-5.5, (PY-18.32)/2), 5.5, 18.32, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.add_patch(Circle((PX-11, PY/2), 0.5, color=line_color, zorder=1))
    ax.add_patch(Rectangle((-2, (PY-7.32)/2), 2, 7.32, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.add_patch(Rectangle((PX, (PY-7.32)/2), 2, 7.32, fill=False, ec=line_color, lw=lw, zorder=1))
    ax.add_patch(Arc((11, PY/2), 18.3, 18.3, theta1=-53, theta2=53, color=line_color, lw=lw, zorder=1))
    ax.add_patch(Arc((PX-11, PY/2), 18.3, 18.3, theta1=127, theta2=233, color=line_color, lw=lw, zorder=1))
 
 
def _aggregate_team_half(events, team_name, period):
    rows = []
    for e in events:
        if e.get("period") != period or e.get("team", {}).get("name") != team_name:
            continue
        if "location" not in e or "player" not in e:
            continue
        rows.append({
            "player": e["player"]["name"],
            "role":   e.get("position", {}).get("name", "Unknown"),
            "x":      e["location"][0],
            "y":      e["location"][1],
        })
    if not rows:
        return pd.DataFrame(columns=["player", "x", "y", "primary_role", "n_events"])
    df = pd.DataFrame(rows)
    return df.groupby("player").agg(
        x=("x", "mean"),
        y=("y", "mean"),
        primary_role=("role", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
        n_events=("x", "size"),
    ).reset_index()
 
 
def _draw_team(ax, agg, S, T, node_map, marker, cmap, t_threshold, label_offset,
               mirror=False, pie_radius=2.7):
    K = S.shape[1]
    PX, PY = 120.0, 80.0
 
    agg = agg.copy()
    if mirror:
        agg["x"] = PX - agg["x"]
        agg["y"] = PY - agg["y"]
 
    def assign(role):
        if role in node_map:
            return int(np.argmax(S[node_map[role], :]))
        return -1
 
    agg["group"] = agg["primary_role"].apply(assign)
    agg = agg[agg["group"] >= 0].reset_index(drop=True)
    agg["n_events"] = agg["n_events"].astype(int)
    agg = agg.nlargest(11, "n_events").reset_index(drop=True)
    if agg.empty:
        return {}, []
 
    # Argmax-based centroids: lands each centroid in the real spatial zone
    # of the players assigned to that state, instead of collapsing to the
    # weighted middle of the pitch.
    centroids = {}
    for k in range(K):
        sub = agg[agg["group"] == k]
        if len(sub) > 0:
            centroids[k] = (float(sub["x"].mean()), float(sub["y"].mean()))
 
    group_color = {g: cmap(g % cmap.N) for g in range(K)}
    max_T = max(T.max(), 1e-9)
 
    # ── Players (pie-chart markers) ──
    for _, row in agg.iterrows():
        parts = str(row["player"]).split()
        short = f"{parts[0][0]}. {parts[-1]}" if len(parts) > 1 else row["player"]
 
        v_idx = node_map.get(row["primary_role"])
        if v_idx is not None:
            probs = S[v_idx, :]
            probs = probs / probs.sum()
        else:
            probs = np.zeros(K)
            probs[int(row["group"])] = 1.0
 
        cx, cy = float(row["x"]), float(row["y"])
 
        # Soft drop shadow under the pie
        shadow = mpatches.Circle((cx + 0.35, cy - 0.45), pie_radius,
                                 facecolor="black", alpha=0.35,
                                 edgecolor="none", zorder=4)
        ax.add_patch(shadow)
 
        nonzero = [(k, p) for k, p in enumerate(probs) if p > 1e-3]
        total_kept = sum(p for _, p in nonzero) or 1.0
        theta = 90.0
        for k, p in nonzero:
            ang = 360.0 * (p / total_kept)
            wedge = Wedge(center=(cx, cy), r=pie_radius,
                          theta1=theta, theta2=theta + ang,
                          facecolor=group_color[k],
                          edgecolor="white", linewidth=1.0,
                          zorder=5)
            ax.add_patch(wedge)
            theta += ang
 
        # Outer ring
        ring = mpatches.Circle((cx, cy), pie_radius, fill=False,
                               edgecolor="white", linewidth=2.0, zorder=6)
        ax.add_patch(ring)
 
        # Tiny triangle indicator outside the pie if this is the away team
        if marker == "^":
            tri_h, tri_w = 1.3, 1.7
            triangle = mpatches.Polygon(
                [(cx - tri_w, cy - pie_radius - 0.4),
                 (cx + tri_w, cy - pie_radius - 0.4),
                 (cx,         cy - pie_radius - tri_h - 0.4)],
                closed=True, facecolor="white",
                edgecolor="black", linewidth=0.6, zorder=6)
            ax.add_patch(triangle)
 
        # Player name label
        name_off = pie_radius + 1.6 if label_offset > 0 else -(pie_radius + 1.6)
        text_obj = ax.annotate(
            short, (cx, cy + name_off),
            color="white", fontsize=10, fontweight="bold",
            ha="center",
            va="top" if name_off < 0 else "bottom",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black",
                      alpha=0.78, edgecolor="white", linewidth=0.6),
        )
        text_obj.set_path_effects([withStroke(linewidth=2, foreground="black")])
 
    return group_color, sorted(centroids.keys())
 
 
def plot_dual_half_with_hmm_flow(
    json_path,
    team_names,
    S_list, T_list, B_list,
    node_maps,
    period=1,
    t_threshold=0.10,
    save_path="dual_half_flow.png",
):
    team1, team2 = team_names
 
    with open(json_path, "r", encoding="utf-8") as f:
        events = json.load(f)
 
    agg1 = _aggregate_team_half(events, team1, period)
    agg2 = _aggregate_team_half(events, team2, period)
    if agg1.empty and agg2.empty:
        raise ValueError(f"No events for either team in period={period}")
 
    fig, ax = plt.subplots(figsize=(16, 10))
    BG = "#0d1f0d"
    ax.set_facecolor(BG)
    fig.patch.set_facecolor(BG)
    _draw_pitch(ax, line_color="#f5f5f5", lw=2.0)
 
    cmap1 = plt.get_cmap("tab10")
    cmap2 = plt.get_cmap("Set2")
 
    gc1, gp1 = _draw_team(ax, agg1, S_list[0], T_list[0], node_maps[0],
                          marker="o", cmap=cmap1,
                          t_threshold=t_threshold, label_offset=-3.5,
                          mirror=False)
    gc2, gp2 = _draw_team(ax, agg2, S_list[1], T_list[1], node_maps[1],
                          marker="^", cmap=cmap2,
                          t_threshold=t_threshold, label_offset=3.5,
                          mirror=True)
 
    ax.set_xlim(-3, 123); ax.set_ylim(83, -3)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
 
    # ── In-pitch legend boxes ──
    # Two compact legends placed inside empty pitch zones (the corners
    # behind each team's goalkeeper). Coordinates are in pitch units so
    # they stay locked to the field, not the figure.
    def _draw_inpitch_legend(x, y, title, items, marker_shape, anchor="left"):
        """items = [(color, label), ...]; (x,y) is the top-left if anchor='left'
        and top-right if anchor='right'."""
        line_h = 4.0
        box_w = 23.0
        box_h = 4.0 + line_h * len(items) + 2.5  # title + items + padding
        if anchor == "right":
            x0 = x - box_w
        else:
            x0 = x
        # Background panel
        panel = mpatches.FancyBboxPatch(
            (x0, y), box_w, box_h,
            boxstyle="round,pad=0.6,rounding_size=1.0",
            facecolor="black", alpha=0.62,
            edgecolor="white", linewidth=1.0,
            zorder=9,
        )
        ax.add_patch(panel)
        # Title
        ax.text(x0 + box_w / 2, y + 2.6, title,
                color="white", fontsize=10, fontweight="bold",
                ha="center", va="center", zorder=10)
        # Items
        for k, (color, label) in enumerate(items):
            cy = y + 5.5 + k * line_h
            cx = x0 + 3.0
            if marker_shape == "o":
                ax.add_patch(mpatches.Circle(
                    (cx, cy), 1.3, facecolor=color,
                    edgecolor="white", linewidth=1.0, zorder=10))
            else:
                tri_w = 1.5
                tri_h = 2.2
                ax.add_patch(mpatches.Polygon(
                    [(cx - tri_w, cy + tri_h / 2),
                     (cx + tri_w, cy + tri_h / 2),
                     (cx,         cy - tri_h / 2)],
                    closed=True, facecolor=color,
                    edgecolor="white", linewidth=1.0, zorder=10))
            ax.text(cx + 3.2, cy, label,
                    color="white", fontsize=10, fontweight="bold",
                    ha="left", va="center", zorder=10)
 
    barca_items = [(gc1[g], f"Group {g + 1}") for g in gp1]
    sevi_items  = [(gc2[g], f"Group {g + 1}") for g in gp2]
 
    # Barça legend in upper-left (their own defensive third, behind Stegen)
    _draw_inpitch_legend(x=2.5, y=2.5,
                         title=f"{team1} groups",
                         items=barca_items, marker_shape="o",
                         anchor="left")
    # Sevilla legend in upper-right (their own defensive third, behind Vaclík)
    _draw_inpitch_legend(x=117.5, y=2.5,
                         title=f"{team2} groups",
                         items=sevi_items, marker_shape="^",
                         anchor="right")
 
    # Direction-of-attack labels along the bottom of the pitch
    ax.text(15, 78, f"{team1} →", color="white", fontsize=11,
            fontweight="bold", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black",
                      alpha=0.6, edgecolor="white", linewidth=0.6))
    ax.text(105, 78, f"← {team2}", color="white", fontsize=11,
            fontweight="bold", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black",
                      alpha=0.6, edgecolor="white", linewidth=0.6))
 
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {save_path}")
    return save_path



def export_matrices_for_latex(team_names, S_list, T_list, node_maps, output_dir):
    """
    Exports tuples of S and T matrices into 3-column text files 
    (X, Y, Value) specifically formatted for LaTeX pgfplots.
    Also exports a companion labels file for the S matrix Y-axis.
    """
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    for i, team in enumerate(team_names):
        # Clean the team name for safe filenames (e.g., "Atlético Madrid" -> "Atletico_Madrid")
        safe_team_name = team.replace(" ", "_").replace("é", "e")
        
        # 1. Reverse the node map to get Index -> Role mapping
        curr_node_map = node_maps[i]
        rev_node_map = {idx: role for role, idx in curr_node_map.items()}
        
        matrices = {
            "S": S_list[i],
            "T": T_list[i]
        }
        
        for mat_name, matrix in matrices.items():
            if matrix is None:
                continue
                
            # Get grid coordinates
            rows, cols = matrix.shape
            x, y = np.meshgrid(np.arange(cols), np.arange(rows))
            
            # Flatten into 3 columns: X, Y, Value
            data = np.column_stack((x.flatten(), y.flatten(), matrix.flatten()))
            
            # Save the matrix data to a text file
            filename = os.path.join(output_dir, f"{mat_name}_{safe_team_name}.txt")
            np.savetxt(filename, data, header="x y val", comments="", fmt="%.5f")
            
            print(f"Exported {mat_name} matrix for {team} to {filename}")
            
            # 2. If it's the S matrix, export the role labels for the LaTeX Y-axis
            if mat_name == "S":
                labels_filename = os.path.join(output_dir, f"S_labels_{safe_team_name}.txt")
                
                # Extract labels in the exact order of the matrix rows (0 to rows-1)
                # Clean the strings so LaTeX doesn't crash on special characters
                ordered_labels = [
                    rev_node_map.get(r, f"Node {r}").replace("&", "\\&") 
                    for r in range(rows)
                ]
                
                with open(labels_filename, "w", encoding="utf-8") as f:
                    # Write as a comma-separated string ready for pgfplots
                    f.write(",".join(ordered_labels))
                
                print(f"  -> Exported LaTeX Y-axis labels for S to {labels_filename}")