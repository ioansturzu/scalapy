# conf.py - Sphinx configuration for scalapy

import os
import sys
from datetime import datetime

# Make the project root importable so "import scalapy" uses the source package.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
  sys.path.insert(0, ROOT_DIR)

project = "scalapy"
author = "Ioan Sturzu"
current_year = datetime.now().year
copyright = (
    f"2014, J. Richard Shaw; "
    f"2025, {author}"
)

# General configuration
extensions = [
  "sphinx.ext.autodoc",
  "sphinx.ext.autosummary",
  "sphinx.ext.napoleon",
  "sphinx.ext.viewcode",
  "sphinx.ext.todo",
  "myst_parser",
  "sphinx_autodoc_typehints",
  "sphinx_copybutton",
  "sphinx_design",
  "sphinxcontrib.bibtex",  # added for citations/bibliography
]

autosummary_generate = True
autodoc_typehints = "description"
todo_include_todos = True

# Mock heavy/compiled dependencies so docs can be built without MPI and
# compiled extensions on CI runners.
autodoc_mock_imports = [
  "mpi4py",
  "scalapy.blacs",
  "scalapy.mpi3util",
  "scalapy.lowlevel.pblas",
  "scalapy.lowlevel.scalapack",
  "scalapy.lowlevel.redist",
]

# BibTeX configuration
bibtex_bibfiles = ["refs.bib"]
# Optional: set a default style; 'plain' matches the tutorial/user_guide
bibtex_default_style = "plain"

# Allow both .rst and .md (via MyST)
source_suffix = {
  ".rst": "restructuredtext",
  ".md": "markdown",
}

templates_path = ["_templates"]
exclude_patterns = [
  "_build",
  "Thumbs.db",
  ".DS_Store",
  "**/__pycache__",
  "../build",
  "../qq",
  "../scalapy.egg-info",
]

# HTML output
html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]

html_theme_options = {
  "show_prev_next": False,
  "navigation_depth": 3,
}

# Optional: logo and favicon placeholders
# html_logo = "_static/logo.png"
# html_favicon = "_static/favicon.ico"
