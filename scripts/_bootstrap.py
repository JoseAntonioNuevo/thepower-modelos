# GUÍA DE LECTURA · scripts/_bootstrap.py
# Permite ejecutar scripts desde la terminal con python scripts/archivo.py.
# Añade la raíz del proyecto a las rutas donde Python busca el paquete curso.
# Unifica la salida de texto en UTF-8 para que Windows, macOS y Linux se comporten igual.
# No instala dependencias ni modifica los archivos del proyecto.

# Traduce nombres de codificación ("UTF8", "utf_8"…) a un nombre canónico comparable.
import codecs

# Consulta la codificación local del sistema (en Windows suele ser cp1252, no UTF-8).
import locale

# Path permite construir rutas, comprobar archivos y leer/escribir sin concatenar separadores a mano.
from pathlib import Path

# Gestiona rutas de importación y el intérprete actual de Python.
import sys

# Añade la raíz al principio de sys.path para importar el paquete curso desde un script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# En Windows, cuando la salida va a un archivo o a otra orden (> o |), Python usa la
# codificación local (cp1252) y falla al imprimir caracteres como "→" que puede devolver
# un modelo. Se fuerza UTF-8 en stdout y stderr para imprimir igual en cualquier sistema.
for stream in (sys.stdout, sys.stderr):
    # reconfigure solo existe en flujos de texto reales: un StringIO de los tests se deja igual.
    if hasattr(stream, "reconfigure") and stream.encoding:
        # Solo cambia los flujos que aún no son UTF-8; los demás quedan exactamente como estaban.
        if codecs.lookup(stream.encoding).name != "utf-8":
            # Cambia la codificación del flujo sin cerrarlo; lo ya escrito no se modifica.
            stream.reconfigure(encoding="utf-8")


# Exige el modo UTF-8 de Python cuando la codificación local no es UTF-8 (Windows).
# Los scripts *_negocio_v2.py usan curso/negocio_v2.py, congelado por hash: lee archivos
# sin indicar encoding y, con cp1252, estropearía las tildes del prompt y del catálogo.
def require_utf8_mode():
    # sys.flags.utf8_mode vale 1 con python -X utf8 o con la variable PYTHONUTF8=1.
    if sys.flags.utf8_mode:
        # Con el modo UTF-8 activo, cualquier lectura sin encoding usa UTF-8: nada que hacer.
        return
    # locale.getencoding() devuelve la codificación local real, sin tener en cuenta el modo UTF-8.
    if codecs.lookup(locale.getencoding()).name != "utf-8":
        # Detiene el script antes de leer datos o conectar, con el comando exacto que funciona.
        raise SystemExit(
            "La codificación local no es UTF-8 (habitual en Windows). Ejecuta: python -X utf8 "
            + " ".join(sys.argv)
        )
