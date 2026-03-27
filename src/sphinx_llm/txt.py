# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Sphinx extension to generate markdown files alongside HTML files.

This extension hooks into the Sphinx build process to create markdown versions
of all documents using the sphinx_markdown_builder.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, metadata
from pathlib import Path
from typing import Any, Union

from docutils import nodes
from sphinx.application import Sphinx
from sphinx.errors import ExtensionError
from sphinx.util import logging

from .version import __version__

logger = logging.getLogger(__name__)


class MarkdownGenerator:
    """Generates markdown files using sphinx_markdown_builder."""

    def __init__(self, app: Sphinx):
        self.app = app
        self.generated_markdown_files = []  # Track generated markdown files
        self.page_docnames = {}  # Maps primary target Path -> docname
        self.docname_to_mdfile = {}  # Maps docname -> primary target Path
        self.meta_descriptions = {}  # Maps docname -> description from .. meta::
        self.outdir = None
        self.md_build_dir = None
        self.md_build_process = None
        self.md_build_logfile = tempfile.NamedTemporaryFile(
            mode="w", delete=False, prefix="sphinx_llm_output_", suffix=".log"
        )
        self.parallel = None

    def setup(self):
        """Set up the extension."""
        self.app.connect("builder-inited", self.build_llms_txt)
        self.app.connect("doctree-resolved", self.collect_meta_descriptions)

    def collect_meta_descriptions(self, app, doctree, docname):
        """Collect meta descriptions from doctree nodes during build."""
        for node in doctree.findall(nodes.meta):
            if node.get("name") == "description":
                self.meta_descriptions[docname] = node.get("content", "")
                break

    def _load_all_meta_descriptions(self):
        """Load meta descriptions from all doctrees (cached or fresh).

        On incremental builds, doctree-resolved only fires for changed pages.
        This method reads all cached doctrees to ensure complete coverage.
        """
        for docname in self.app.env.all_docs:
            if docname in self.meta_descriptions:
                continue
            try:
                doctree = self.app.env.get_doctree(docname)
                for node in doctree.findall(nodes.meta):
                    if node.get("name") == "description":
                        self.meta_descriptions[docname] = node.get("content", "")
                        break
            except Exception:
                logger.debug("Could not load doctree for %s", docname, exc_info=True)

    def build_llms_txt(self, app: Sphinx):
        """Generate markdown files using sphinx_markdown_builder and concatenate them into llms.txt."""
        self.outdir = Path(app.builder.outdir)
        self.md_build_dir = self.outdir / "_markdown_build"
        self.parallel = getattr(self.app.config, "llms_txt_build_parallel", True)
        self.suffix_mode = getattr(self.app.config, "llms_txt_suffix_mode", "auto")

        # Backward compatibility: treat "both" as "auto"
        if self.suffix_mode == "both":
            self.suffix_mode = "auto"

        # Validate suffix_mode configuration
        valid_modes = {"file-suffix", "url-suffix", "auto", "replace"}
        if self.suffix_mode not in valid_modes:
            raise ExtensionError(
                f"Invalid llms_txt_suffix_mode: {self.suffix_mode!r}. "
                f"Must be one of {valid_modes}"
            )

        if app.builder and app.builder.name == "markdown":
            return

        if not app.builder or app.builder.name not in ["html", "dirhtml"]:
            logger.info(
                "llms.txt generation only works with HTML builders (html or dirhtml), skipping..."
            )
            return

        # Start the markdown builder subproces in the background
        if self.parallel:
            self.build_markdown_files()
        else:
            logger.info(
                "Option llms_txt_build_parallel is set to False, will build markdown files after the primary build is finished"
            )
            self.app.connect("build-finished", self.build_markdown_files, priority=100)
        # Once the primary build is finished, combine the markdown files
        self.app.connect("build-finished", self.combine_builds, priority=101)

    def combine_builds(self, app: Sphinx, exception: Union[Exception, None]):
        """Combine the markdown files into llms-full.txt and llms.txt and merge the build outputs together."""
        if exception:
            logger.warning("Skipping build combination due to build error")
            return

        if not self.md_build_process:
            logger.warning(
                "Markdown build process not found, skipping build output combination"
            )
            return

        if self.md_build_process.poll() is None:
            logger.info("Waiting for markdown build subprocess to finish...")
            self.md_build_process.wait()
            logger.info("Markdown build subprocess finished")

        if self.md_build_process.returncode != 0:
            logger.error(
                f"Markdown build subprocess failed with return code {self.md_build_process.returncode},"
            )
            with open(self.md_build_logfile.name, encoding="utf-8") as logfile:
                logger.error(logfile.read())
            return

        try:
            # Copy markdown files to the main output directory
            self.copy_markdown_files()

            # Load meta descriptions from all doctrees (including cached)
            self._load_all_meta_descriptions()

            # Concatenate all markdown files into llms-full.txt
            if getattr(self.app.config, "llms_txt_full_build", True):
                self.build_llms_full_txt()

            # Create sitemap in llms.txt
            self.create_sitemap()
        finally:
            # Clean up temporary build directory
            if self.md_build_dir.exists():
                shutil.rmtree(self.md_build_dir)

    def build_markdown_files(self, *_):
        # Create temporary markdown build directory
        self.md_build_dir.mkdir(exist_ok=True)
        try:
            # Build markdown files using sphinx-markdown-builder
            sphinx_build_cmd = [
                sys.executable,
                "-m",
                "sphinx",
                "-b",
                "markdown",
                str(self.app.srcdir),
                str(self.md_build_dir),
            ]

            # When building sequentially we can reuse the doctree directory from the primary build
            # but in parallel builds these may clobber each other so we need to use a separate one
            if not self.parallel:
                sphinx_build_cmd.append("-d")
                sphinx_build_cmd.append(str(self.app.doctreedir))

            logger.info(
                f"Spawning additional sphinx subprocess to build markdown files for llms.txt: {' '.join(sphinx_build_cmd)}"
            )
            try:
                logger.info(
                    f"Subprocess output available at: {self.md_build_logfile.name}"
                )

                with self.md_build_logfile:
                    self.md_build_process = subprocess.Popen(
                        sphinx_build_cmd,
                        stdout=self.md_build_logfile,
                        stderr=self.md_build_logfile,
                    )
            except Exception as exc:
                logger.error(f"Failed to run sphinx-build subprocess: {exc}")
        except Exception as e:
            logger.error(f"Failed to generate markdown files: {e}")

    def _determine_suffix_targets(
        self, file_suffix_target: Path, url_suffix_target: Path
    ) -> tuple[list[Path], Path]:
        """Determine target file paths based on suffix mode.

        Returns:
            Tuple of (list of all targets, primary target)
        """
        if self.suffix_mode == "file-suffix":
            return [file_suffix_target], file_suffix_target
        elif self.suffix_mode == "url-suffix":
            return [url_suffix_target], url_suffix_target
        elif self.suffix_mode == "auto":
            # Use file-suffix as primary (spec-compliant)
            return [file_suffix_target, url_suffix_target], file_suffix_target
        raise ExtensionError(
            f"Unhandled suffix mode in _determine_suffix_targets: {self.suffix_mode!r}"
        )

    def _get_dirhtml_root_index_targets(self, new_name: str) -> tuple[list[Path], Path]:
        """Get targets for root index file in dirhtml builder."""
        if self.suffix_mode == "replace":
            replace_target = self.outdir / "index.md"
            return [replace_target], replace_target

        file_suffix_target = self.outdir / new_name  # index.html.md
        url_suffix_target = self.outdir / "index.md"  # index.md
        return self._determine_suffix_targets(file_suffix_target, url_suffix_target)

    def _get_dirhtml_nested_index_targets(
        self, rel_path: Path, new_name: str
    ) -> tuple[list[Path], Path]:
        """Get targets for nested index file in dirhtml builder (e.g., subdir/index.rst)."""
        if self.suffix_mode == "replace":
            replace_target = self.outdir / rel_path.parent / "index.md"
            return [replace_target], replace_target

        file_suffix_target = (
            self.outdir / rel_path.parent / new_name
        )  # subdir/index.html.md
        url_suffix_target = self.outdir / f"{rel_path.parent}.md"  # subdir.md
        return self._determine_suffix_targets(file_suffix_target, url_suffix_target)

    def _get_dirhtml_non_index_targets(self, rel_path: Path) -> tuple[list[Path], Path]:
        """Get targets for non-index file in dirhtml builder."""
        if self.suffix_mode == "replace":
            replace_target = self.outdir / rel_path.with_suffix("") / "index.md"
            return [replace_target], replace_target

        file_suffix_target = self.outdir / rel_path.with_suffix("") / "index.html.md"
        url_suffix_target = self.outdir / rel_path.with_suffix(".md")
        return self._determine_suffix_targets(file_suffix_target, url_suffix_target)

    def _get_html_targets(
        self, rel_path: Path, base_name: str, new_name: str
    ) -> tuple[list[Path], Path]:
        """Get targets for html builder."""
        if self.suffix_mode == "replace":
            # Replace mode: foo.md (replace .html with .md)
            replace_target = (
                self.outdir / rel_path.parent / f"{base_name}.md"
                if rel_path.parent != Path(".")
                else self.outdir / f"{base_name}.md"
            )
            return [replace_target], replace_target

        # Default behavior: foo.html.md
        target_file = (
            self.outdir / rel_path.parent / new_name
            if rel_path.parent != Path(".")
            else self.outdir / new_name
        )
        return [target_file], target_file

    def _get_target_paths(self, md_file: Path) -> tuple[list[Path], Path]:
        """Determine target file locations based on builder and file type.

        Returns:
            Tuple of (list of all target files, primary target for llms-full.txt)
        """
        rel_path = md_file.relative_to(self.md_build_dir)
        base_name = rel_path.stem
        new_name = f"{base_name}.html.md"

        if self.app.builder and self.app.builder.name == "dirhtml":
            # dirhtml builder has special handling for index files
            if base_name == "index" and rel_path.parent == Path("."):
                return self._get_dirhtml_root_index_targets(new_name)
            elif base_name == "index":
                return self._get_dirhtml_nested_index_targets(rel_path, new_name)
            else:
                return self._get_dirhtml_non_index_targets(rel_path)
        else:
            # Other builders (html) use simpler path structure
            return self._get_html_targets(rel_path, base_name, new_name)

    def copy_markdown_files(self):
        """Copy markdown files from build directory to output directory."""
        md_files = list(self.md_build_dir.rglob("*.md"))
        self.generated_markdown_files = []

        for md_file in md_files:
            target_files, primary_target = self._get_target_paths(md_file)

            # Copy the file to all target locations
            for target_file in target_files:
                target_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(md_file, target_file)

            # Only add the primary target to avoid duplicates in llms-full.txt
            if primary_target:
                self.generated_markdown_files.append(primary_target)
                rel_path = md_file.relative_to(self.md_build_dir)
                docname = str(rel_path.with_suffix(""))
                self.page_docnames[primary_target] = docname
                self.docname_to_mdfile[docname] = primary_target

        logger.info(f"Generated {len(self.generated_markdown_files)} context files")

    def build_llms_full_txt(self):
        # Concatenate all markdown files into llms-full.txt
        llms_txt_path = self.outdir / "llms-full.txt"
        with open(llms_txt_path, "w", encoding="utf-8") as llms_txt:
            # Sort files to ensure index.html.md comes first
            sorted_files = sorted(
                self.generated_markdown_files,
                key=lambda x: (x.name not in ("index.html.md", "index.md"), x.name),
            )

            for md_file in sorted_files:
                with open(md_file, encoding="utf-8") as f:
                    llms_txt.write(f"# {md_file.name}\n\n")
                    llms_txt.write(f.read())
                    llms_txt.write("\n\n")
        logger.info(f"Concatenated full context into: {llms_txt_path}")

    def get_project_description(self) -> str:
        """Get the description of the project."""
        project_title = getattr(self.app.config, "project", "Documentation")
        if (
            hasattr(self.app.config, "llms_txt_description")
            and self.app.config.llms_txt_description
        ):
            return self.app.config.llms_txt_description

        try:
            meta_description = metadata(project_title).get("Description")
            if meta_description:
                return meta_description
        except PackageNotFoundError:
            pass

        if hasattr(self.app.config, "html_title") and self.app.config.html_title:
            return self.app.config.html_title

        return f"Documentation for {project_title}"

    def create_sitemap(self):
        """Create llms.txt sitemap(s) — flat or hierarchical based on config."""
        if getattr(self.app.config, "llms_txt_hierarchical", False):
            root_doc = getattr(self.app.config, "root_doc", "index")
            self._create_hierarchical_sitemaps(root_doc)
        else:
            self._create_flat_sitemap()

    def _create_flat_sitemap(self):
        """Create a single flat markdown sitemap in llms.txt."""
        llms_txt_path = self.outdir / "llms.txt"

        with open(llms_txt_path, "w", encoding="utf-8") as sitemap:
            # Write the title
            project_title = getattr(self.app.config, "project", "Documentation")
            sitemap.write(f"# {project_title}\n\n")

            # Add description
            for line in self.get_project_description().strip().split("\n"):
                sitemap.write(f"> {line}\n")
            sitemap.write("\n\n")

            # Add project details if available
            if hasattr(self.app.config, "copyright") and self.app.config.copyright:
                sitemap.write(f"{self.app.config.copyright}\n\n")

            # Write the main content section
            sitemap.write("## Pages\n\n")

            # Sort files to ensure index.html.md comes first
            sorted_files = sorted(
                self.generated_markdown_files,
                key=lambda x: (x.name not in ("index.html.md", "index.md"), x.name),
            )

            for md_file in sorted_files:
                # Extract title from the markdown file
                title = self.extract_title_from_markdown(md_file)

                # Create the URL based on the relative path from output directory
                rel_path = md_file.relative_to(self.outdir)
                url = str(rel_path)

                # Write the link
                sitemap.write(
                    f"- [{title}]({url}): {self.get_page_description(md_file)}\n"
                )

            logger.info(f"Created llms.txt sitemap: {llms_txt_path}")

    def _get_toctree_children(self, docname: str) -> list[str]:
        """Get direct toctree children of a document from the Sphinx environment."""
        if not hasattr(self.app.env, "toctree_includes"):
            return []
        return self.app.env.toctree_includes.get(docname, [])

    def _get_llms_txt_dir(self, docname: str) -> Path:
        """Get the output directory where this docname's llms.txt should be placed."""
        parent = Path(docname).parent
        if str(parent) == ".":
            return self.outdir
        return self.outdir / parent

    def _get_title_for_docname(self, docname: str) -> str:
        """Get title for a docname by looking up its markdown file."""
        md_file = self.docname_to_mdfile.get(docname)
        if md_file and md_file.exists():
            return self.extract_title_from_markdown(md_file)
        return docname.split("/")[-1].replace("_", " ").title()

    def _get_meta_description(self, docname: str) -> str:
        """Get the meta description for a docname from .. meta:: :description:."""
        return self.meta_descriptions.get(docname, "")

    def _write_llms_txt(
        self,
        output_path: Path,
        title: str,
        description: str,
        entry_docnames: list[str],
        child_sections: list[tuple[str, str, str]],
        is_root: bool = False,
    ):
        """Write a single llms.txt file.

        Args:
            output_path: Path to write the llms.txt file.
            title: Title for the llms.txt header.
            description: Description for the llms.txt header.
            entry_docnames: List of docnames to list as page entries.
            child_sections: List of (title, relative_path_to_child_llms_txt, description).
            is_root: Whether this is the root llms.txt (includes copyright).
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        llms_txt_dir = output_path.parent

        with open(output_path, "w", encoding="utf-8") as sitemap:
            sitemap.write(f"# {title}\n\n")

            for line in description.strip().split("\n"):
                sitemap.write(f"> {line}\n")
            sitemap.write("\n\n")

            if (
                is_root
                and hasattr(self.app.config, "copyright")
                and self.app.config.copyright
            ):
                sitemap.write(f"{self.app.config.copyright}\n\n")

            sitemap.write("## Pages\n\n")

            for docname in entry_docnames:
                md_file = self.docname_to_mdfile.get(docname)
                if not md_file or not md_file.exists():
                    logger.warning(
                        f"No markdown file found for docname '{docname}', skipping"
                    )
                    continue

                entry_title = self.extract_title_from_markdown(md_file)
                rel_path = os.path.relpath(md_file, llms_txt_dir)
                entry_description = (
                    self._get_meta_description(docname)
                    or self.get_page_description(md_file)
                )
                sitemap.write(f"- [{entry_title}]({rel_path}): {entry_description}\n")

            if child_sections:
                sitemap.write("\n## Sections\n\n")
                for section_title, rel_llms_path, section_description in child_sections:
                    sitemap.write(
                        f"- [{section_title}]({rel_llms_path}): {section_description}\n"
                    )

        logger.info(f"Created llms.txt: {output_path}")

    def _collect_toctree_entries(
        self,
        docname: str,
        parent_dir: Path,
        dir_entries: dict[Path, list[str]],
        dir_sections: dict[Path, list[tuple[str, str, str]]],
        dir_meta: dict[Path, tuple[str, str, bool]],
        visited: set,
    ):
        """Recursively collect toctree entries grouped by output directory.

        Multiple documents in the same directory may have toctree children.
        This method collects all entries per directory so each llms.txt is
        written exactly once with merged contents.
        """
        if docname in visited:
            return
        visited.add(docname)

        children = self._get_toctree_children(docname)
        if not children:
            return

        llms_txt_dir = self._get_llms_txt_dir(docname)

        # Initialize this directory's data if first time seeing it
        if llms_txt_dir not in dir_entries:
            dir_entries[llms_txt_dir] = []
            dir_sections[llms_txt_dir] = []

            root_doc = getattr(self.app.config, "root_doc", "index")
            is_root = docname == root_doc
            if is_root:
                title = getattr(self.app.config, "project", "Documentation")
                description = self.get_project_description()
            else:
                title = self._get_title_for_docname(docname)
                description = self._get_meta_description(docname)
            dir_meta[llms_txt_dir] = (title, description, is_root)

        # Partition children into leaf pages and sections
        for child in children:
            if self._get_toctree_children(child):
                child_llms_dir = self._get_llms_txt_dir(child)

                if child_llms_dir != llms_txt_dir:
                    # Different directory — section link only (not a page)
                    child_llms_path = child_llms_dir / "llms-sections.txt"
                    child_title = self._get_title_for_docname(child)
                    child_md = self.docname_to_mdfile.get(child)
                    child_description = self._get_meta_description(child) or (
                        self.get_page_description(child_md) if child_md else ""
                    )
                    rel = os.path.relpath(child_llms_path, llms_txt_dir)
                    section_entry = (child_title, rel, child_description)
                    if section_entry not in dir_sections[llms_txt_dir]:
                        dir_sections[llms_txt_dir].append(section_entry)
                else:
                    # Same directory — list as page (no separate llms.txt)
                    dir_entries[llms_txt_dir].append(child)

                self._collect_toctree_entries(
                    child, llms_txt_dir, dir_entries, dir_sections, dir_meta, visited
                )
            else:
                # Leaf child — page entry
                dir_entries[llms_txt_dir].append(child)

    def _create_hierarchical_sitemaps(self, docname: str):
        """Create hierarchical llms.txt files following the toctree structure.

        Uses a two-pass approach: first collects all entries grouped by output
        directory, then writes each llms.txt exactly once.
        """
        dir_entries: dict[Path, list[str]] = {}
        dir_sections: dict[Path, list[tuple[str, str, str]]] = {}
        dir_meta: dict[Path, tuple[str, str, bool]] = {}
        visited: set = set()

        self._collect_toctree_entries(
            docname, self.outdir, dir_entries, dir_sections, dir_meta, visited
        )

        # Handle root with no toctree — still create an empty llms.txt
        root_dir = self._get_llms_txt_dir(docname)
        if root_dir not in dir_entries:
            title = getattr(self.app.config, "project", "Documentation")
            description = self.get_project_description()
            dir_entries[root_dir] = []
            dir_sections[root_dir] = []
            dir_meta[root_dir] = (title, description, True)

        # Write one llms.txt / llms-sections.txt per directory
        for llms_txt_dir, entries in dir_entries.items():
            title, description, is_root = dir_meta[llms_txt_dir]
            filename = "llms.txt" if is_root else "llms-sections.txt"
            llms_txt_path = llms_txt_dir / filename
            sections = dir_sections.get(llms_txt_dir, [])
            self._write_llms_txt(
                llms_txt_path, title, description, entries, sections, is_root
            )

    def extract_title_from_markdown(self, md_file: Path) -> str:
        """Extract the title from a markdown file."""
        try:
            with open(md_file, encoding="utf-8") as f:
                content = f.read()
                lines = content.split("\n")

                # Look for the first heading (starts with #)
                for line in lines:
                    line = line.strip()
                    if line.startswith("#"):
                        title = line.lstrip("#").strip()
                        return title

                # If no heading found, try to get title from filename
                base_name = md_file.stem.replace(".html", "")
                if base_name == "index":
                    return "Home"
                return base_name.replace("_", " ").title()
        except Exception:
            # Fallback to filename without extension
            base_name = md_file.stem.replace(".html", "")
            if base_name == "index":
                return "Home"
            return base_name.replace("_", " ").title()

    def get_page_description(self, md_file: Path) -> str:
        """Get a brief description of the page content."""
        docname = self.page_docnames.get(md_file)
        if docname and docname in self.meta_descriptions:
            return self.meta_descriptions[docname]

        try:
            with open(md_file, encoding="utf-8") as f:
                content = f.read()
                lines = content.split("\n")
                anchor = re.compile(r"^<a\b[^>]*>\s*</a>$", re.IGNORECASE)

                # Skip HTML comments and look for the first meaningful paragraph
                for line in lines:
                    line = line.strip()
                    # Skip empty lines, headings, anchors, and HTML comments
                    if (
                        line
                        and not line.startswith("#")
                        and not line.startswith("<!--")
                        and not line.startswith("-->")
                        and not line.startswith("..")
                        and not anchor.match(line)
                        and len(line) > 10
                    ):  # Ensure it's substantial content
                        return line[:100] + "..." if len(line) > 100 else line

                # Fallback descriptions based on filename
                base_name = md_file.stem.replace(".html", "")
                if base_name == "index":
                    return "Main documentation page"
                elif base_name == "test":
                    return "Testing and example page"
                else:
                    return "Page content"
        except Exception:
            # Fallback descriptions based on filename
            base_name = md_file.stem.replace(".html", "")
            if base_name == "index":
                return "Main documentation page"
            elif base_name == "test":
                return "Testing and example page"
            else:
                return "Page content"


def setup(app: Sphinx) -> dict[str, Any]:
    """Set up the Sphinx extension."""
    app.add_config_value("llms_txt_description", "", "env")
    app.add_config_value("llms_txt_build_parallel", True, "env")
    app.add_config_value("llms_txt_suffix_mode", "auto", "env")
    app.add_config_value("llms_txt_full_build", True, "env")
    app.add_config_value("llms_txt_hierarchical", False, "env")
    generator = MarkdownGenerator(app)
    generator.setup()

    return {
        "version": __version__,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
