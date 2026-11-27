from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory
)
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError

import os
import uuid
import cv2
import numpy as np

from procesamiento import procesar_imagen

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "resultados")

EXTENSIONES_PERMITIDAS = {"jpg", "jpeg", "png"}

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)


def extension_permitida(nombre):
    return (
        "." in nombre
        and nombre.rsplit(".", 1)[1].lower()
        in EXTENSIONES_PERMITIDAS
    )


# PÁGINA PRINCIPAL
@app.route("/")
def inicio():
    return render_template("index.html")


# PROCESAMIENTO DE IMÁGENES
@app.route("/procesar", methods=["POST"])
def procesar():
    try:
        if "imagen" not in request.files:
            return jsonify({
                "error": "No se recibió ninguna imagen."
            }), 400

        archivo = request.files["imagen"]
        metodo = request.form.get("metodo", "")

        if archivo.filename == "":
            return jsonify({
                "error": "Debes seleccionar una imagen."
            }), 400

        if not extension_permitida(archivo.filename):
            return jsonify({
                "error": "Solo se permiten archivos JPG, JPEG y PNG."
            }), 400

        metodos_validos = {
            "clahe",
            "gauss",
            "mediana",
            "canny",
            "segmentacion",
            "morfologia"
        }

        if metodo not in metodos_validos:
            return jsonify({
                "error": "Selecciona un método de procesamiento válido."
            }), 400

        # Identificador único para cada procesamiento
        identificador = uuid.uuid4().hex

        carpeta_subida = os.path.join(
            UPLOAD_FOLDER,
            identificador
        )

        carpeta_resultado = os.path.join(
            RESULT_FOLDER,
            identificador
        )

        os.makedirs(carpeta_subida, exist_ok=True)
        os.makedirs(carpeta_resultado, exist_ok=True)

        # Nombre seguro del archivo
        nombre_seguro = secure_filename(archivo.filename)

        if not nombre_seguro:
            raise ValueError("El nombre del archivo no es válido.")

        ruta_archivo = os.path.join(
            carpeta_subida,
            nombre_seguro
        )

        archivo.save(ruta_archivo)

        # Verificar que el contenido sea realmente una imagen
        try:
            with Image.open(ruta_archivo) as imagen_pil:
                if imagen_pil.format not in ("JPEG", "PNG"):
                    raise ValueError(
                        "El contenido no corresponde a JPG, JPEG o PNG."
                    )

                imagen_pil.verify()

        except (UnidentifiedImageError, OSError):
            raise ValueError(
                "El archivo está dañado o no es una imagen válida."
            )

        # Leer imagen con OpenCV en escala de grises
        datos = np.fromfile(
            ruta_archivo,
            dtype=np.uint8
        )

        imagen = cv2.imdecode(
            datos,
            cv2.IMREAD_GRAYSCALE
        )

        if imagen is None or imagen.size == 0:
            raise ValueError("No se pudo leer la imagen.")

        # Ejecutar procesamiento
        resultado = procesar_imagen(
            imagen,
            metodo,
            carpeta_resultado
        )

        # Información para el frontend
        resultado["id"] = identificador
        resultado["archivo"] = nombre_seguro

        resultado["tipo"] = nombre_seguro.rsplit(
            ".", 1
        )[1].upper()

        resultado["url_original"] = (
            f"/resultado/{identificador}/original.png"
        )

        resultado["url_procesada"] = (
            f"/resultado/{identificador}/procesada.png"
        )

        return jsonify({
            "success": True,
            "mensaje": "Imagen procesada correctamente.",
            "datos": resultado
        })

    except ValueError as error:
        return jsonify({
            "error": str(error)
        }), 400

    except Exception:
        app.logger.exception(
            "Ocurrió un error durante el procesamiento."
        )

        return jsonify({
            "error": "Ocurrió un error interno al procesar la imagen."
        }), 500


# ----------------------------------
# MOSTRAR IMÁGENES RESULTANTES
# ----------------------------------
@app.route("/resultado/<identificador>/<nombre>")
def mostrar_resultado(identificador, nombre):
    if (
        len(identificador) != 32
        or any(c not in "0123456789abcdef" for c in identificador)
    ):
        return "Ruta no válida", 404

    if nombre not in {"original.png", "procesada.png"}:
        return "Archivo no permitido", 404

    carpeta = os.path.join(
        RESULT_FOLDER,
        identificador
    )

    return send_from_directory(
        carpeta,
        nombre
    )


# ----------------------------------
# CONTROL DE ARCHIVOS GRANDES
# ----------------------------------
@app.errorhandler(413)
def archivo_grande(error):
    return jsonify({
        "error": "El archivo supera el tamaño máximo permitido de 10 MB."
    }), 413


# ----------------------------------
# INICIAR SERVIDOR
# ----------------------------------
if __name__ == "__main__":
    puerto = int(os.environ.get("PORT", 5000))
    modo_debug = os.environ.get("FLASK_DEBUG", "False").lower() == "true"

    print("--------------------------------------")
    print("       BIOMEDICAL IMAGE LAB")
    print("--------------------------------------")
    print(f"Servidor iniciado en puerto {puerto}")
    print("--------------------------------------")

    app.run(
        host="0.0.0.0",
        port=puerto,
        debug=modo_debug
    )
