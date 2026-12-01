# DiffNeuSim project page

The project page of the paper that introduces DiffNeuSim, in its own repository (`neumovelab/diffneusim-web`, branch
`main`). Plain HTML, CSS and JavaScript with relative paths and no build step, so GitHub Pages can serve the branch as
it is. Its address will be https://diffneusim.neumove.org/ (the `CNAME` file).

The simulator and its musculoskeletal models are at https://github.com/neumovelab/diffneusim, and the code and results of
the paper's experiments are at https://github.com/neumovelab/diffneusim-experiments.

The page follows the manuscript: the title, authors and links, the paper video (embedded from the lab's YouTube channel)
and the abstract, then one section per main-text figure (Figs. 1 to 5, each the paper's own figure in `media/paper/`,
rendered from the manuscript's PDFs, with a summary from the Results and the matching clips), the recorded rollouts in
the 3D viewer, and the BibTeX entry.

## Preview

```bash
python3 -m http.server 8000      # from this folder, then open http://localhost:8000
```

## Layout

| path | what it holds |
|---|---|
| `index.html` | the page, with the paper and the software described for search engines (JSON-LD in its head) |
| `CNAME`, `.nojekyll` | the custom domain, and serving files as they are |
| `robots.txt`, `sitemap.xml` | for search engines: everything may be crawled; the sitemap lists the page |
| `assets/css/site.css`, `assets/js/site.js` | styles (light first, dark through `prefers-color-scheme`) and the small script: lazy video loops, reveal on scroll, copy buttons, the film dialog, opening the 3D viewer |
| `data/numbers.json` | every number the page shows, with what it measures and the paper's figure or section that states it |
| `media/` | video loops (H.264, muted, with posters and phone variants), the paper figures and the share card (`share/og.jpg`) |
| `viewer/` | the 3D viewer, loaded only when it is opened: `viewer.js` (the dialog and its controls), `kin.js` (the bodies' kinematics and muscle paths), `gl.js` (a WebGL2 port of the paper renderer's look), `viewer.css` |
| `viewer/data/` | three of the simulator's shipped bodies, their bone meshes and recorded rollouts of the paper's policies (6.4 MB), with `NOTICE.txt` and `LICENSES/`: these files derive from the shipped bodies and are for non-commercial use only |
| `tools/check_numbers.py` | checks the page against `numbers.json` |
| `tools/encode_media.sh` | re-encodes the loops from the paper video's clean render plates |

## Numbers

The page shows each number inside an element marked `data-n="key"`; `data/numbers.json` gives the key its value and the
paper's figure or section.

```bash
python3 tools/check_numbers.py            # the page matches numbers.json; no em dashes
python3 tools/check_numbers.py --sync     # after numbers.json changes, rewrite the page from it
```

## Placeholders

- Checkpoints: the paper's trained policies follow as a download.
