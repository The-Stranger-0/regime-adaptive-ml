import nbformat, glob
from nbclient import NotebookClient
for p in sorted(glob.glob("notebooks/*.ipynb")):
    nb = nbformat.read(p, 4)
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": "notebooks"}}).execute()
    nbformat.write(nb, p); print("ok", p, sum(1 for c in nb.cells if c.cell_type == "code" and any(o.get("output_type") == "error" for o in c.get("outputs", []))), "errors")
