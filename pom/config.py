"""
Pomegranate settings. Edit the lists here; names are case-insensitive.
Same rules as scan_report.py v2 (that file stays as a standalone report tool).
"""

import sys
from pathlib import Path

def _drives():
    """Every fixed or removable drive that is plugged in now (C:, D:, E:, USB sticks...)."""
    try:
        import ctypes
        import string
        mask = ctypes.windll.kernel32.GetLogicalDrives()
        out = []
        for i, letter in enumerate(string.ascii_uppercase):
            root = f"{letter}:\\"
            if mask >> i & 1 and ctypes.windll.kernel32.GetDriveTypeW(root) in (2, 3):   # removable, fixed
                out.append(root)
        return out or ["C:\\", "D:\\"]
    except Exception:
        return ["C:\\", "D:\\"]


ROOTS = _drives()
HOME = Path(__file__).resolve().parent.parent          # D:\Pomegranate
DB_PATH = HOME / "data" / "pomegranate.db"

# ---- levels -----------------------------------------------------------------
# full  - content gets indexed in later steps
# names - only file names / paths
# chat  - names for now, chat parsers come in step 7
# apps  - only one entry per installed app / game, files inside are not listed
# skip  - ignored completely

SKIP_NAMES = {
    "windows", "windows.old", "$recycle.bin", "system volume information",
    "recovery", "perflogs", "windowsapps", "wpsystem", "wudownloadcache",
    "boot", "msocache", "$windows.~bt", "$windows.~ws", "$winreagent",
    "config.msi", "programdata", "appdata", "onedrivetemp",
    "node_modules", ".git", ".svn", ".hg", "__pycache__", ".venv", "venv",
    "site-packages", ".gradle", ".m2", ".cargo", ".rustup", ".nuget", ".npm",
    ".yarn", ".pnpm-store", ".cache", ".mypy_cache", ".pytest_cache",
    ".next", ".nuxt", ".turbo", ".parcel-cache", ".vs", ".idea",
    ".conda", "anaconda3", "miniconda3",
}
SKIP_PATHS = {str(HOME)}          # don't index Pomegranate's own database and thumbnails

APPS_NAMES = {"program files", "program files (x86)", "gog games", "xboxgames",
              "steamapps", "epic games"}
APPS_PATHS = {r"D:\DR", r"D:\DS2", r"C:\Python313", r"C:\gcc-15.2.0-old",
              r"C:\Users\Public\REV Hardware Client", r"C:\Users\Public\MiniTool GA Uploader",
              r"C:\vcpkg", r"C:\mingw64",
              # leftover Microsoft installer folders (eula.rtf, SetupResources.dll per language)
              r"C:\9bf3f01b9b0bc1e60cb5cc1d", r"C:\3093967ee5d8ba2cde",
              r"C:\cec36498bcb65ffd4762b289953322"}

NAMES_NAMES = {".vscode", ".cursor", ".antigravity", ".antigravity-ide", ".docker",
               ".local", ".serena", "go", ".dotnet", ".templateengine", ".redhat",
               ".skiko", ".lmstudio", ".ollama", ".arduinoide", ".continuum",
               ".copilot", ".cristalix", "blenderkit_data", ".claude-worktrees",
               ".claude"}
NAMES_PATHS = {r"C:\Users\adila\OneDrive\Документы\Arduino\libraries"}

# chat sources: only folders that actually hold conversations.
# The rest of .claude (plugins, skills, scripts) is names-only.
CHAT_NAMES = {".gemini"}
CHAT_PATH_ENDINGS = [r"\.claude\projects"]     # Claude Code session transcripts (.jsonl)
CHAT_PATHS = set()

SKIP_IN_ENGINE_PROJECT = {"library", "temp", "logs", "obj", "intermediate",
                          "deriveddatacache", "binaries", "saved"}

NAMES_ONLY_EXTS = {".exe", ".msi", ".dll", ".sys", ".jar", ".apk", ".iso", ".appx", ".msix",
                   ".msu", ".cab", ".pdb", ".a", ".lib", ".o", ".so", ".dex", ".pak",
                   ".asar", ".appxbundle", ".ilk", ".sym", ".pyi", ".map", ".mca", ".blend1"}
SKIP_FILE_NAMES = {"pagefile.sys", "hiberfil.sys", "swapfile.sys", "dumpstack.log.tmp",
                   "desktop.ini", "thumbs.db"}
JUNK_SUFFIXES = [".без названия"]      # WhatsApp: "abc.js.без названия" -> "abc.js"

PROJECT_MARKER_FILES = {"package.json", "cargo.toml", "pyproject.toml", "requirements.txt",
                        "go.mod", "pom.xml", "build.gradle", "cmakelists.txt", "project.godot"}
PROJECT_MARKER_DIRS = {".git", "projectsettings"}
PROJECT_MARKER_EXTS = {".sln", ".uproject", ".blend", ".ino"}

CATEGORIES = {
    "image":   {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".ico", ".svg", ".exr", ".hdr", ".tga", ".dds"},
    "heic":    {".heic", ".heif"},
    "raw":     {".cr2", ".cr3", ".nef", ".arw", ".dng", ".orf", ".rw2", ".raf"},
    "video":   {".mp4", ".mkv", ".mov", ".avi", ".webm", ".wmv", ".flv", ".m4v", ".ts", ".3gp", ".vob"},
    "audio":   {".mp3", ".wav", ".ogg", ".m4a", ".flac", ".aac", ".opus", ".wma"},
    "pdf":     {".pdf"},
    "office":  {".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".odt", ".odp", ".ods", ".rtf"},
    "text":    {".txt", ".md", ".csv", ".json", ".jsonl", ".xml", ".yaml", ".yml", ".log", ".ini", ".toml", ".html", ".htm", ".css"},
    "code":    {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".kt", ".c", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs",
                ".lua", ".gd", ".glsl", ".hlsl", ".shader", ".ino", ".ipynb", ".sh", ".bat", ".ps1", ".sql"},
    "3d":      {".blend", ".fbx", ".obj", ".gltf", ".glb", ".stl", ".usd", ".usda", ".unity", ".prefab", ".mat", ".3mf"},
    "cad":     {".step", ".stp", ".iges", ".igs", ".f3d", ".f3z", ".sldprt", ".sldasm"},
    "archive": {".zip", ".rar", ".7z", ".tar", ".gz", ".xz", ".bz2"},
}

# ---- fingerprint ---------------------------------------------------------------
FP_CHUNK = 64 * 1024      # bytes read from start, middle and end of a file
COMMIT_EVERY = 5000

# ---- meaning search (step 2b) ----------------------------------------------------
EMBED_MODEL = "BAAI/bge-m3"          # picked with embed_test.py: best quality per hour on the GTX 1650
EMBED_MAX_TOKENS = 512
EMBED_BATCH = 8
EMBED_DIR = HOME / "data" / "vectors"
IMAGE_VEC_DIR = HOME / "data" / "image_vectors"     # step 4: SigLIP vectors of pictures / page regions
# pieces from these folders / file types stay in keyword search only (not yours, or noise)
MEANING_SKIP_PARTS = ["\\Packages\\JenovaMSVC", "TerraFirmaGreg", "\\build\\", "\\intermediates\\",
                      "\\CMakeFiles\\", "\\vcpkg_installed\\", "\\dist-electron\\", "\\$SysReset\\",
                      "\\.obsidian\\plugins\\",
                      "_files\\",          # assets of saved web pages (page.html + page_files\)
                      "\\.claude.json"]
# E: (copy of the old PC): installed programs, engines, SDKs, game libraries. Keyword search keeps
# them; meaning vectors, OCR and picture index skip them (user's choice, 2026-12-11: "on that disk yes").
E_PROGRAM_PARTS = ["\\Adobe Photoshop", "\\unity\\", "\\Unity Hub\\", "\\6000.0.41f1\\", "\\2020.3.22f1\\",
                   "\\curseforge\\", "\\Microsoft VS Code\\", "\\ffmpeg", "\\arduino-ide",
                   "\\blender-2.", "\\android studio\\", "\\$SysReset\\", "\\rev hardware client\\",
                   "\\.pio\\", "\\SDI_R", "\\ev3-micropython", "\\mmc-develop", "\\MultiMC\\",
                   "\\system.sav\\", "\\Meshroom-", "\\Games\\", "\\go\\", "\\Program Files",
                   "\\Natro", "\\BlenderGIS", "\\Procedural Crowds", "\\Lazy Motion Library",
                   "\\FtcRobotController\\", "\\Downloaded Web Sites\\"]


def program_junk(path):
    """True for files of installed programs on E: (not the user's own files)."""
    p = path.lower()
    return p.startswith("e:\\") and any(s.lower() in p for s in E_PROGRAM_PARTS)


MEANING_SKIP_EXTS = {".log"}
# OCR also skips these: copies of other images made by apps (thumbnail caches)
OCR_SKIP_PARTS = ["\\.thumbnails\\", "\\AppData\\Local\\Microsoft\\Windows\\Explorer\\"]


# ---- test mode ----------------------------------------------------------------------
# Any script run with --test works on the test folder and its own database, never on the real index:
#     python index_text.py --test      python eval_run.py working --test --rerank
# New methods are proven here first; the real index is touched only after, and only where they apply.
TEST_FILES = HOME / "testset"       # not "*_files": that name is skipped as a saved web page
TEST = "--test" in sys.argv
if TEST:
    sys.argv.remove("--test")
    DB_PATH = HOME / "data" / "test.db"
    EMBED_DIR = HOME / "data" / "test_vectors"
    IMAGE_VEC_DIR = HOME / "data" / "test_image_vectors"
    ROOTS = [str(TEST_FILES)]
    SKIP_PATHS = set()


def to_test_path(path):
    """C:\\Загрузки\\x.pdf -> D:\\Pomegranate\\testset\\C\\Загрузки\\x.pdf (test answers keep their real paths)."""
    if len(path) > 2 and path[1] == ":":
        return str(TEST_FILES / path[0].upper()) + path[2:]
    return path
