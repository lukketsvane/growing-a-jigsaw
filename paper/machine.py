"""Architecture of the shared score network and its training loss."""

from paper.ink import WASH, WHITE, B, G, K, Plate


def system():
    p = Plate("system", 239)
    p.head("a", 0, 10, "One shared network for every candidate piece")

    def layer(x, y, w, h, depth, title, desc, anchor="above"):
        for i in reversed(range(depth)):
            p.rect(x + i * 1.6, y - i * 1.6, w, h, K, 0.57, WHITE if i else WASH)
        tx = x + w / 2 + 0.8 * (depth - 1)
        p.text(
            tx,
            y + h + 11 if anchor == "below" else y - 9 - (depth - 1) * 1.6,
            title,
            "B",
            9.6,
            K,
            "mid",
        )
        if desc:
            p.text(
                tx,
                y + h + 21 if anchor == "below" else y + 11 + h,
                desc,
                "I",
                8.6,
                K,
                "mid",
            )

    # Arrows follow activations including skip connections and prior.
    layer(10, 42, 12, 42, 3, "12", "inputs")
    layer(53, 42, 11, 42, 3, "12", "fine", "below")
    layer(104, 63, 12, 26, 3, "12", "half", "below")
    layer(161, 84, 17, 17, 5, "24", "quarter", "below")
    layer(233, 63, 12, 26, 3, "12", "half", "below")
    layer(290, 42, 11, 42, 3, "12", "fine", "below")
    layer(365, 42, 12, 42, 1, "1", "score")
    p.arrow((29, 62), (49, 62))
    p.arrow((70, 65), (101, 76))
    p.arrow((123, 77), (158, 92))
    p.arrow((188, 91), (230, 76))
    p.arrow((251, 76), (287, 65))
    p.line((60, 37), (60, 24), B, 0.7)
    p.line((60, 24), (297, 24), B, 0.7)
    p.arrow((297, 24), (297, 36), B, 0.7)
    p.line((111, 58), (111, 46), B, 0.7)
    p.line((111, 46), (240, 46), B, 0.7)
    p.arrow((240, 46), (240, 57), B, 0.7)
    p.text(176, 21, "concatenate", "I", 8.9, B, "mid")
    p.text(176, 42, "concatenate", "I", 8.9, B, "mid")
    p.arrow((308, 62), (337, 62))
    p.dot(344, 62, 5.7, WHITE, K, 0.74)
    p.text(344, 64.9, "+", "B", 11.0, K, "mid")
    p.arrow((350, 62), (361, 62))
    p.text(323, 55, "residual", "I", 8.7, K, "mid")
    p.path([(10, 72), (2.5, 72), (2.5, 130), (344, 130)], G, 0.68)
    p.arrow((344, 130), (344, 71), G, 0.68)
    p.text(278, 125, "initial score", "I", 9.0, K, "mid")
    p.head("b", 0, 154, "Training on a set of competing scores")

    def node(x, w, t1, t2):
        p.rect(x, 174, w, 32, K, 0.55)
        p.text(x + w / 2, 187, t1, "R", 10, K, "mid")
        p.text(x + w / 2, 199, t2, "I", 9.6, K, "mid")

    node(0.5, 63, "All scores", "n fields")
    node(84, 58, "Margins", "per pixel")
    node(162, 66, "Widest path", "per root")
    node(249, 65, "Area quotas", "one donor")
    node(335, 64, "Joint loss", "per gap")
    for x1, x2 in [(64, 82), (143, 160), (229, 247), (315, 333)]:
        p.arrow((x1 + 2, 190), (x2, 190))
    p.line((31, 206), (31, 229))
    p.arrow((31, 229), (96, 229))
    p.text(
        102, 232, "Choose the winner, trace shared curves, read the SVG back.", "R", 10
    )
    p.text(101, 221, "Inference", "I", 9.0, B)
    p.path([(83, 168), (83, 165), (399, 165), (399, 168)], B, 0.57)
    p.text(399, 159, "Gradients return through the limiting pixels", "I", 8.8, B, "end")
    p.finish()


if __name__ == "__main__":
    system()
