from PIL import Image

from vncult.eval.gallery import font, main, wrap


def test_font_covers_vietnamese():
    f = font(20)
    # A font without these glyphs draws them all as the same "missing glyph" box.
    boxes = {f.getmask(ch).getbbox() for ch in "ếộưđ"}
    assert len(boxes) > 1


def test_wrap_respects_width():
    f = font(15)
    lines = wrap("mandarin collar and side slit of a qipao, red lanterns everywhere", f, 150)
    assert len(lines) > 1
    assert all(f.getlength(line) <= 150 or " " not in line for line in lines)
    assert wrap("", f, 150) == []


def test_gallery_with_one_render(tmp_path, capsys):
    renders = tmp_path / "renders"
    (renders / "ao_dai").mkdir(parents=True)
    Image.new("RGB", (64, 64), "red").save(renders / "ao_dai" / "scene__seed0.png")
    notes = tmp_path / "notes.yaml"
    notes.write_text('ao_dai: "qipao collar"\n', encoding="utf-8")
    out = tmp_path / "fig" / "gallery.png"

    assert main(["--renders", str(renders), "--annotations", str(notes), "--out", str(out),
                 "--thumb", "64"]) == 0

    gallery = Image.open(out)
    assert gallery.width == 10 + 210 + 4 * (64 + 10)
    assert (tmp_path / "fig" / "gallery" / "ao_dai.png").exists()
    assert not (tmp_path / "fig" / "gallery" / "tet.png").exists()
    # The main grid shows one seed: 6 concepts x 4 templates + 5 controls x 2 templates.
    assert "1 of 34 cells rendered" in capsys.readouterr().out


def test_gallery_without_renders_fails(tmp_path):
    assert main(["--renders", str(tmp_path), "--out", str(tmp_path / "g.png")]) == 1
