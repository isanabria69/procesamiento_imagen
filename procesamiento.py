import os
import cv2
import numpy as np


def procesar_imagen(imagen, metodo, carpeta_resultado):

    os.makedirs(carpeta_resultado, exist_ok=True)

    if imagen is None or imagen.size == 0:
        raise ValueError("La imagen está vacía o no es válida.")

    if imagen.ndim != 2:
        raise ValueError("Se esperaba una imagen en escala de grises.")

    original = imagen.copy()

    # 1. MEJORAMIENTO DE CONTRASTE CLAHE
    if metodo == "clahe":

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        procesada = clahe.apply(original)

    # 2. FILTRO GAUSSIANO
    elif metodo == "gauss":

        procesada = cv2.GaussianBlur(
            original,
            (5, 5),
            0
        )

    # 3. FILTRO DE MEDIANA
    elif metodo == "mediana":

        procesada = cv2.medianBlur(
            original,
            5
        )

    # 4. DETECCIÓN DE BORDES CANNY
    elif metodo == "canny":

        procesada = cv2.Canny(
            original,
            50,
            150
        )

    # 5. SEGMENTACIÓN ADAPTATIVA
    elif metodo == "segmentacion":

        procesada = cv2.adaptiveThreshold(
            original,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

    # 6. OPERACIÓN MORFOLÓGICA
    elif metodo == "morfologia":

        kernel = np.ones((3, 3), np.uint8)

        procesada = cv2.morphologyEx(
            original,
            cv2.MORPH_OPEN,
            kernel
        )

    else:
        raise ValueError("Método de procesamiento no válido.")

    # Guardar imágenes
    ruta_original = os.path.join(
        carpeta_resultado,
        "original.png"
    )

    ruta_procesada = os.path.join(
        carpeta_resultado,
        "procesada.png"
    )

    if not cv2.imwrite(ruta_original, original):
        raise ValueError("No se pudo guardar la imagen original.")

    if not cv2.imwrite(ruta_procesada, procesada):
        raise ValueError("No se pudo guardar la imagen procesada.")

    # ESTADÍSTICAS
    media_original = float(np.mean(original))
    desviacion_original = float(np.std(original))

    media_procesada = float(np.mean(procesada))
    desviacion_procesada = float(np.std(procesada))

    diferencia = cv2.absdiff(original, procesada)

    porcentaje_modificado = (
        np.count_nonzero(diferencia) /
        diferencia.size
    ) * 100

    # HISTOGRAMA
    histograma = cv2.calcHist(
        [original],
        [0],
        None,
        [256],
        [0, 256]
    )

    histograma = histograma.flatten().astype(int).tolist()

    # COMPONENTES CONECTADOS
    _, binaria = cv2.threshold(
        procesada,
        127,
        255,
        cv2.THRESH_BINARY
    )

    cantidad_etiquetas, etiquetas = cv2.connectedComponents(
        binaria
    )

    # Se excluye el fondo (etiqueta 0)
    cantidad_objetos = max(0, cantidad_etiquetas - 1)

    resultado = {
        "metodo": metodo,
        "ancho": int(original.shape[1]),
        "alto": int(original.shape[0]),
        "media_original": round(media_original, 2),
        "desviacion_original": round(desviacion_original, 2),
        "media_procesada": round(media_procesada, 2),
        "desviacion_procesada": round(desviacion_procesada, 2),
        "porcentaje_modificado": round(float(porcentaje_modificado), 2),
        "cantidad_objetos": int(cantidad_objetos),
        "histograma": histograma,
        "imagen_original": "original.png",
        "imagen_procesada": "procesada.png"
    }

    return resultado
