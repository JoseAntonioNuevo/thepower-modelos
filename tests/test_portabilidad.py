# GUÍA DE LECTURA · tests/test_portabilidad.py
# Reglas que mantienen el curso igual en Windows, macOS y Linux.
# Analizan el código (AST), los nombres de Git y la salida de texto, sin modelos ni red.

# ast recorre el código como árbol: encuentra llamadas sin ejecutarlas.
import ast

# Lee los notebooks, que son archivos JSON con celdas.
import json

# Copia las variables de entorno para lanzar un Python hijo con otra codificación.
import os

# Ejecuta git y un Python hijo; capture_output recoge su salida como bytes.
import subprocess

# Gestiona rutas de importación y el intérprete actual de Python.
import sys

# Organiza pruebas y aserciones; los tests se ejecutan solo al invocarlos.
import unittest

# Lanza varios scripts a la vez para que la prueba de arranque tarde poco.
from concurrent.futures import ThreadPoolExecutor

# Path permite construir rutas, comprobar archivos y leer/escribir sin concatenar separadores a mano.
from pathlib import Path

# Objeto con atributos libres: sustituye a sys solo dentro de _bootstrap durante un test.
from types import SimpleNamespace

# Sustituye temporalmente sys/locale para simular un Windows con cp1252.
from unittest.mock import patch

# Raíz del repositorio: todas las rutas de este archivo se calculan desde aquí.
ROOT = Path(__file__).resolve().parents[1]
# Permite importar _bootstrap igual que lo importan los scripts.
sys.path.insert(0, str(ROOT / "scripts"))
# Ajusta stdout/stderr a UTF-8 y ofrece require_utf8_mode para los scripts Nébula v2.
import _bootstrap  # noqa: E402

# Archivos congelados por hash en experimentos registrados: editarlos invalidaría su evidencia.
FROZEN = {"curso/negocio_v2.py", "curso/negocio_v2_metricas.py"}
# curso/gemini_laboratorio.py ya escribe en UTF-8 y su hash queda registrado en cada laboratorio
# del alumno: editarlo rompería laboratorios en curso. Sus recibos se leen en el mismo equipo,
# así que el salto CRLF que Windows añade al escribir no cambia ninguna comprobación.
LF_EXCEPTIONS = FROZEN | {"curso/gemini_laboratorio.py"}
# Módulos que solo existen en macOS/Linux: importarlos rompe el script en Windows.
UNIX_ONLY = {"fcntl", "grp", "pty", "pwd", "resource", "termios", "tty"}
# Nombres de dispositivo que Windows no permite como archivo, con cualquier extensión.
WINDOWS_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10)
}
# Caracteres prohibidos en nombres de archivo de Windows.
WINDOWS_FORBIDDEN = set('<>:"|?*\\')


# Lista los archivos versionados; sin Git (copia descargada en ZIP) el test se omite.
def git_lines(test, *args):
    # try/except: un equipo sin Git o una carpeta sin .git no es un fallo del curso.
    try:
        # -z separa con el byte nulo: admite espacios y tildes en las rutas.
        out = subprocess.run(
            ["git", "-C", str(ROOT), *args, "-z"],
            capture_output=True,
            check=True,
        ).stdout
    # FileNotFoundError: no hay git; CalledProcessError: la carpeta no es un repositorio.
    except (FileNotFoundError, subprocess.CalledProcessError):
        # Omite la prueba con el motivo, en lugar de darla por superada.
        test.skipTest("Se necesita una copia clonada con Git")
    # Devuelve cada entrada como texto; Git guarda las rutas en UTF-8 y con "/".
    return [line for line in out.decode("utf-8").split("\0") if line]


# Devuelve (nombre, código) de cada .py versionado y de cada celda de código de los notebooks.
def python_sources(test):
    # Archivos versionados: no se analizan entornos virtuales ni carpetas locales.
    files = git_lines(test, "ls-files")
    # Recorre los archivos Python del repositorio.
    for name in (f for f in files if f.endswith(".py")):
        # Lee el código en UTF-8, como hace Python al importarlo.
        yield name, (ROOT / name).read_text(encoding="utf-8")
    # Recorre los notebooks: cada celda de código se analiza como un archivo aparte.
    for name in (f for f in files if f.endswith(".ipynb")):
        # El notebook es JSON: la lista "cells" contiene el texto de cada celda.
        cells = json.loads((ROOT / name).read_text(encoding="utf-8"))["cells"]
        # enumerate numera las celdas para señalar la que falla.
        for number, cell in enumerate(cells):
            # Solo las celdas de código; las de Markdown no se ejecutan.
            if cell["cell_type"] == "code":
                # Quita líneas mágicas (!pip, %time), que no son sintaxis Python.
                lines = [
                    line
                    for line in "".join(cell["source"]).splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                ]
                # Nombre legible del origen: notebook y número de celda.
                yield f"{name}#celda{number}", "\n".join(lines)


# Devuelve el argumento indicado por nombre o, si no, por posición; None si no aparece.
def argument(call, keyword, position):
    # Busca primero el argumento con nombre (encoding="utf-8").
    for item in call.keywords:
        # Coincide el nombre del argumento.
        if item.arg == keyword:
            # Devuelve el nodo del valor, sin evaluarlo.
            return item.value
    # Si no tiene nombre, puede ir en su posición dentro de la llamada.
    return call.args[position] if len(call.args) > position else None


# Recorre las llamadas de texto (open, read_text, write_text) y devuelve qué les falta.
def text_io_problems(name, source):
    # Lista de problemas encontrados en este archivo: (línea, descripción).
    problems = []
    # Recorre todos los nodos del árbol sintáctico del archivo.
    for node in ast.walk(ast.parse(source)):
        # Solo interesan las llamadas a funciones o métodos.
        if not isinstance(node, ast.Call):
            # Cualquier otro nodo se ignora.
            continue
        # Función llamada: open(...) es un Name; ruta.open(...) es un Attribute.
        func = node.func
        # Nombre de la función o del método llamado.
        called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        # open() incorporado: open(archivo, modo, buffering, encoding, errors, newline).
        if called == "open" and isinstance(func, ast.Name):
            # Posiciones del modo, encoding y newline en open().
            mode_at, encoding_at, newline_at = 1, 3, 5
        # Path.open(): open(modo, buffering, encoding, errors, newline); os.open es binario.
        elif called == "open" and not (
            isinstance(func.value, ast.Name) and func.value.id == "os"
        ):
            # Posiciones del modo, encoding y newline en Path.open().
            mode_at, encoding_at, newline_at = 0, 2, 4
        # Path.read_text(encoding, errors): solo necesita encoding.
        elif called == "read_text":
            # Sin encoding, Windows lee con cp1252 y estropea tildes o falla.
            if argument(node, "encoding", 0) is None:
                # Registra la línea y el problema.
                problems.append((node.lineno, "read_text sin encoding"))
            # No hay nada más que comprobar en una lectura.
            continue
        # Path.write_text(datos, encoding, errors, newline): necesita encoding y newline.
        elif called == "write_text":
            # Sin encoding, Windows escribe en cp1252.
            if argument(node, "encoding", 1) is None:
                # Registra la línea y el problema.
                problems.append((node.lineno, "write_text sin encoding"))
            # Sin newline, Windows convierte cada "\n" en "\r\n" y cambian los bytes.
            if argument(node, "newline", 3) is None:
                # Registra la línea y el problema.
                problems.append((node.lineno, "write_text sin newline"))
            # Llamada revisada.
            continue
        # Cualquier otra función no abre archivos de texto.
        else:
            # Pasa al nodo siguiente.
            continue
        # Nodo del modo; sin modo, open lee texto ("r").
        mode_node = argument(node, "mode", mode_at)
        # Modo como texto si es una constante; un modo calculado no se puede revisar.
        mode = "r" if mode_node is None else getattr(mode_node, "value", None)
        # Un modo calculado en tiempo de ejecución se marca para revisarlo a mano.
        if not isinstance(mode, str):
            # Registra la línea y el problema.
            problems.append((node.lineno, "open con modo no constante"))
            # No se puede saber si es texto o binario.
            continue
        # Los modos binarios ("rb", "wb") no usan codificación ni traducen saltos de línea.
        if "b" in mode:
            # Pasa al nodo siguiente.
            continue
        # Texto sin encoding: depende de la configuración regional del equipo.
        if argument(node, "encoding", encoding_at) is None:
            # Registra la línea y el problema.
            problems.append((node.lineno, f"open({mode!r}) sin encoding"))
        # Escritura de texto sin newline: CRLF en Windows.
        if set(mode) & set("wax+") and argument(node, "newline", newline_at) is None:
            # Registra la línea y el problema.
            problems.append((node.lineno, f"open({mode!r}) sin newline"))
    # Devuelve los problemas con el nombre del archivo delante.
    return [(name, line, text) for line, text in problems]


# Agrupa las reglas de portabilidad entre Windows, macOS y Linux.
class Portability(unittest.TestCase):
    # Toda lectura o escritura de texto declara UTF-8 (salvo archivos congelados por hash).
    def test_text_io_declares_utf8(self):
        # Problemas de codificación de todos los archivos, menos los congelados.
        found = [
            problem
            for name, source in python_sources(self)
            if name.split("#")[0] not in FROZEN
            for problem in text_io_problems(name, source)
            if "encoding" in problem[2] or "modo" in problem[2]
        ]
        # La lista debe quedar vacía; si no, el mensaje señala archivo y línea.
        self.assertEqual(found, [])

    # Toda escritura de texto fija newline: el archivo tiene los mismos bytes en cualquier sistema.
    def test_text_writes_use_lf(self):
        # Problemas de saltos de línea, menos las excepciones justificadas arriba.
        found = [
            problem
            for name, source in python_sources(self)
            if name.split("#")[0] not in LF_EXCEPTIONS
            for problem in text_io_problems(name, source)
            if "newline" in problem[2]
        ]
        # La lista debe quedar vacía; si no, el mensaje señala archivo y línea.
        self.assertEqual(found, [])

    # Las rutas que se guardan o comparan como texto usan "/", nunca el separador del sistema.
    def test_saved_paths_use_forward_slashes(self):
        # Lista de usos que dependen del separador de Windows ("\").
        found = []
        # Recorre cada archivo Python y celda de notebook.
        for name, source in python_sources(self):
            # Recorre todos los nodos del árbol sintáctico.
            for node in ast.walk(ast.parse(source)):
                # str(ruta.relative_to(...)) da "datos\train.jsonl" en Windows: usar .as_posix().
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "str"
                    and node.args
                    and "relative_to" in ast.unparse(node.args[0])
                ):
                    # Registra archivo, línea y expresión.
                    found.append((name, node.lineno, ast.unparse(node)))
                # os.sep y os.path.sep cambian entre sistemas: no sirven para claves ni hashes.
                if isinstance(node, ast.Attribute) and node.attr in {"sep", "altsep"}:
                    # Registra archivo, línea y expresión.
                    found.append((name, node.lineno, ast.unparse(node)))
        # La lista debe quedar vacía.
        self.assertEqual(found, [])

    # Ningún archivo importa módulos que solo existen en macOS/Linux.
    def test_no_unix_only_modules(self):
        # Lista de importaciones que fallarían en Windows.
        found = []
        # Recorre cada archivo Python y celda de notebook.
        for name, source in python_sources(self):
            # Recorre todos los nodos del árbol sintáctico.
            for node in ast.walk(ast.parse(source)):
                # import x, y
                if isinstance(node, ast.Import):
                    # Primer componente de cada módulo importado.
                    modules = [alias.name.split(".")[0] for alias in node.names]
                # from x import y
                elif isinstance(node, ast.ImportFrom):
                    # Primer componente del módulo de origen.
                    modules = [(node.module or "").split(".")[0]]
                # Cualquier otro nodo no importa nada.
                else:
                    # Pasa al nodo siguiente.
                    continue
                # Registra los módulos exclusivos de Unix encontrados.
                found += [(name, node.lineno, m) for m in modules if m in UNIX_ONLY]
        # La lista debe quedar vacía.
        self.assertEqual(found, [])

    # Los nombres versionados se pueden clonar en Windows, macOS y Linux.
    def test_tracked_names_are_valid_on_every_system(self):
        # Rutas versionadas, siempre con "/".
        files = git_lines(self, "ls-files")
        # Lista de nombres problemáticos.
        found = []
        # Recorre cada ruta.
        for path in files:
            # Revisa cada carpeta y el nombre final.
            for part in path.split("/"):
                # Nombre sin extensiones: "nul.txt" también está reservado en Windows.
                stem = part.split(".")[0].upper()
                # Caracteres prohibidos, punto/espacio final o nombre reservado.
                if (
                    WINDOWS_FORBIDDEN & set(part)
                    or part.endswith((".", " "))
                    or stem in WINDOWS_RESERVED
                ):
                    # Registra la ruta y la parte problemática.
                    found.append((path, part))
            # Windows limita las rutas a 260 caracteres contando la carpeta del clon.
            if len(path) > 180:
                # Registra la ruta demasiado larga.
                found.append((path, "ruta demasiado larga"))
        # Rutas que solo se diferencian en mayúsculas chocan en Windows y macOS.
        lowered = [path.lower() for path in files]
        # Registra cada ruta repetida al ignorar mayúsculas.
        found += [(path, "mayúsculas") for path in files if lowered.count(path.lower()) > 1]
        # La lista debe quedar vacía.
        self.assertEqual(found, [])

    # Sin enlaces simbólicos: Git para Windows los clona como texto plano por defecto.
    def test_no_symbolic_links(self):
        # Formato: "<modo> <hash> <etapa>\t<ruta>"; 120000 indica enlace simbólico.
        links = [
            line.split("\t", 1)[1]
            for line in git_lines(self, "ls-files", "-s")
            if line.startswith("120000 ")
        ]
        # Ningún enlace versionado.
        self.assertEqual(links, [])

    # CLAUDE.md es un archivo normal que importa AGENTS.md (no una copia ni un enlace).
    def test_claude_md_imports_agents_md(self):
        # Líneas del archivo, sin espacios a los lados.
        lines = [
            line.strip()
            for line in (ROOT / "CLAUDE.md").read_text(encoding="utf-8").splitlines()
        ]
        # Claude Code sustituye @AGENTS.md por el contenido de AGENTS.md al cargarlo.
        self.assertIn("@AGENTS.md", lines)

    # Git guarda todos los archivos de texto con LF y los descarga con LF en cualquier sistema.
    def test_repository_text_is_lf(self):
        # .gitattributes debe seguir forzando LF al clonar en Windows.
        attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
        # La regla global de saltos de línea está presente.
        self.assertIn("* text=auto eol=lf", attributes)
        # --eol muestra cómo está guardado cada archivo en el índice: i/lf, i/crlf, i/mixed…
        stored = [line.split()[0] for line in git_lines(self, "ls-files", "--eol")]
        # Ningún archivo guardado con CRLF o con saltos mezclados.
        self.assertEqual([s for s in stored if s in {"i/crlf", "i/mixed"}], [])

    # Los locks se resolvieron para todas las plataformas y con hashes.
    def test_locks_cover_every_platform(self):
        # Revisa ambos locks: contratos y entrenamiento.
        for lock in ("requirements.lock", "requirements-training.lock"):
            # Las primeras líneas guardan el comando con el que uv generó el lock.
            header = (ROOT / lock).read_text(encoding="utf-8")[:400]
            # --universal incluye paquetes de Windows, macOS y Linux (p. ej. colorama).
            self.assertIn("--universal", header, lock)
            # --generate-hashes permite instalar con --require-hashes en cualquier sistema.
            self.assertIn("--generate-hashes", header, lock)

    # Con una salida cp1252 (Windows redirigido a archivo o tubería), los scripts imprimen UTF-8.
    def test_scripts_print_utf8_with_legacy_console_encoding(self):
        # Entorno del hijo: el mismo del test con la salida forzada a cp1252.
        env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
        # Sin el modo UTF-8, para reproducir la configuración habitual de Windows.
        env.pop("PYTHONUTF8", None)
        # Programa mínimo: importa _bootstrap como un script e imprime caracteres fuera de cp1252.
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); import _bootstrap; "
            "print('→ ✓ ñ')"
        )
        # Ejecuta el hijo y captura stdout/stderr como bytes.
        result = subprocess.run(
            [sys.executable, "-c", code, str(ROOT / "scripts")],
            capture_output=True,
            env=env,
        )
        # Sin el ajuste de _bootstrap, print lanzaría UnicodeEncodeError y saldría con 1.
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        # Los bytes son UTF-8; en Windows print escribe "\r\n" y se normaliza para comparar.
        self.assertEqual(result.stdout.replace(b"\r\n", b"\n"), "→ ✓ ñ\n".encode("utf-8"))

    # Cada script arranca y muestra su ayuda con una salida cp1252, como en Windows redirigido.
    def test_every_script_starts_and_shows_help(self):
        # Scripts ejecutables; _bootstrap solo prepara rutas y salida.
        scripts = sorted(
            p for p in (ROOT / "scripts").glob("*.py") if p.name != "_bootstrap.py"
        )
        # Sin ArgumentParser, --help ejecutaría el script de verdad (datos, descargas o APIs).
        missing = [
            p.name for p in scripts if "ArgumentParser" not in p.read_text(encoding="utf-8")
        ]
        # Todos deben tener parser antes de lanzarlos.
        self.assertEqual(missing, [])
        # Salida cp1252 y sin red de Hugging Face: --help no debe descargar nada.
        env = {
            **os.environ,
            "PYTHONIOENCODING": "cp1252",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        # Sin el modo UTF-8, para reproducir la configuración habitual de Windows.
        env.pop("PYTHONUTF8", None)

        # Ejecuta un script con --help y devuelve su nombre y el resultado del proceso.
        def run(path):
            # Los scripts v2 exigen -X utf8 cuando la codificación local no es UTF-8.
            utf8 = ["-X", "utf8"] if path.name.endswith("_negocio_v2.py") else []
            # Proceso hijo con el mismo intérprete; timeout evita que un fallo cuelgue la suite.
            result = subprocess.run(
                [sys.executable, *utf8, str(path), "--help"],
                capture_output=True,
                cwd=ROOT,
                env=env,
                timeout=180,
            )
            # Nombre del script junto al resultado, para señalar cuál falla.
            return path.name, result

        # Cuatro scripts a la vez: suficiente sin saturar un portátil.
        with ThreadPoolExecutor(max_workers=4) as pool:
            # map conserva el orden de los scripts.
            results = list(pool.map(run, scripts))
        # Fallos: código de salida distinto de 0 o ayuda sin la línea usage:.
        failed = [
            (name, result.returncode, result.stderr.decode("utf-8", "replace")[-400:])
            for name, result in results
            if result.returncode != 0 or b"usage:" not in result.stdout
        ]
        # La lista debe quedar vacía; si no, muestra el final del error de cada script.
        self.assertEqual(failed, [])

    # Los scripts Nébula v2 se detienen con el comando correcto si la codificación no es UTF-8.
    def test_frozen_v2_scripts_require_utf8_mode(self):
        # sys simulado sin modo UTF-8 y con la línea de comando de un script v2.
        fake_sys = SimpleNamespace(
            flags=SimpleNamespace(utf8_mode=0),
            argv=["scripts/gemini_negocio_v2.py", "estado"],
        )
        # Simula Windows: sin modo UTF-8 y con codificación local cp1252.
        with (
            patch.object(_bootstrap, "sys", fake_sys),
            patch.object(_bootstrap.locale, "getencoding", return_value="cp1252"),
        ):
            # Debe detener el script antes de leer datos o conectar.
            with self.assertRaises(SystemExit) as stop:
                # Comprobación que hacen los scripts al empezar main().
                _bootstrap.require_utf8_mode()
        # El mensaje incluye el comando exacto para repetirlo con -X utf8.
        self.assertIn("python -X utf8 scripts/gemini_negocio_v2.py estado", str(stop.exception))
        # Con una codificación local UTF-8 (macOS/Linux) no se detiene.
        with (
            patch.object(_bootstrap, "sys", fake_sys),
            patch.object(_bootstrap.locale, "getencoding", return_value="UTF-8"),
        ):
            # No lanza SystemExit.
            _bootstrap.require_utf8_mode()
        # Todo script que importa el evaluador congelado llama a la comprobación al empezar main().
        for path in sorted((ROOT / "scripts").glob("*.py")):
            # Árbol sintáctico del script.
            tree = ast.parse(path.read_text(encoding="utf-8"))
            # Módulos importados con from ... import ...
            sources = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            # Solo los scripts que usan curso/negocio_v2.py o sus métricas.
            if not sources & {"curso.negocio_v2", "curso.negocio_v2_metricas"}:
                # Los demás scripts leen siempre con encoding explícito.
                continue
            # Función main del script.
            main = next(
                n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
            )
            # Su primera instrucción es _bootstrap.require_utf8_mode().
            self.assertEqual(
                ast.unparse(main.body[0]), "_bootstrap.require_utf8_mode()", path.name
            )


# Permite ejecutar este archivo directamente con python tests/test_portabilidad.py.
if __name__ == "__main__":
    # Lanza las pruebas definidas arriba.
    unittest.main()
