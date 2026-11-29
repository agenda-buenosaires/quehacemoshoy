import json
import os
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional
import requests
from apify_client import ApifyClient
from bs4 import BeautifulSoup
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


def cargar_fuentes(ruta_fuentes: str = "fuentes.json") -> tuple[List[str], List[str]]:
    archivo = Path(ruta_fuentes)
    if not archivo.exists():
        raise FileNotFoundError(f"No se encontró {ruta_fuentes} en el repositorio.")
    data = json.loads(archivo.read_text(encoding="utf-8"))
    return data.get("paginas_web", []), data.get("perfiles_instagram", [])


class EventoCultural(BaseModel):
    id: int = Field(description="Número identificador único y correlativo")
    titulo: str = Field(description="Nombre oficial del evento o feria")
    categoria: Literal[
        "Gourmet",
        "Entretenimiento",
        "Música y Recitales",
        "Ferias y Artesanías",
        "Arte y Cultura",
    ] = Field(description="Categoría más adecuada según la temática del evento")
    zona: Literal["Zona Oeste", "Zona Sur", "Zona Norte", "CABA"] = Field(
        description="Región de Buenos Aires a la que pertenece la localidad"
    )
    localidad: str = Field(description="Partido o barrio (ej. Hurlingham, Morón, Palermo, La Plata)")
    lugar: str = Field(
        description="Nombre del espacio y dirección exacta con calle y altura si está disponible (ej. 'Predio Municipal de Hurlingham (Av. Pedro Díaz 1710)' o 'Plaza Dorrego'). No incluir eventos con múltiples sedes sin dirección fija."
    )
    organizador: str = Field(description="Institución, municipio, feria o productora que organiza")
    fecha: str = Field(description="Fecha principal de inicio en formato estricto YYYY-MM-DD")
    fechaTexto: Optional[str] = Field(
        default=None,
        description="Texto legible si abarca varios días (ej. '27, 28 y 29 de noviembre')",
    )
    hora: str = Field(description="Horario del evento (ej. '18:00 hs' o '12:00 a 23:00 hs')")
    precio: str = Field(
        description="Costo de entrada (ej. 'Gratuito', 'Entrada Libre', 'Pago (desde $15.000)')"
    )
    urlCompra: Optional[str] = Field(
        default=None, description="Enlace de compra o información si es un evento pago"
    )
    reservaPrevia: Optional[bool] = Field(
        default=False, description="True si es gratuito pero requiere reserva previa"
    )
    urlReserva: Optional[str] = Field(
        default=None, description="Enlace de reserva previa si corresponde"
    )
    descripcion: str = Field(
        description="Resumen claro y atractivo de 2 o 3 oraciones sobre el evento"
    )


class ListaEventos(BaseModel):
    eventos: List[EventoCultural]


def recolectar_paginas_web(urls: List[str]) -> str:
    texto_total = ""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    }

    for url in urls:
        texto_limpio = ""
        try:
            print(f"   [WEB] Leyendo: {url}")
            resp = requests.get(f"https://r.jina.ai/{url}", headers=headers, timeout=25)
            resp.raise_for_status()
            texto_limpio = resp.text.strip()[:15000]
        except Exception:
            try:
                resp = requests.get(url, headers=headers, timeout=15)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "nav", "footer", "header"]):
                    tag.decompose()
                texto_limpio = soup.get_text(separator="\n", strip=True)[:15000]
            except Exception as e:
                print(f"   [AVISO WEB] No se pudo leer {url}: {e}")

        if texto_limpio:
            print(f"   [WEB OK] Extraídos {len(texto_limpio)} caracteres de {url}")
            texto_total += f"\n--- FUENTE WEB ({url}) ---\n{texto_limpio}\n"

    return texto_total


def recolectar_instagrams(usuarios: List[str], posts_por_perfil: int = 3) -> List[dict]:
    token = os.environ.get("APIFY_API_TOKEN")
    if not token or not usuarios:
        if not token:
            print("   [AVISO IG] No hay APIFY_API_TOKEN configurado, se omite Instagram.")
        return []

    usuarios_limpios = [
        u.replace("https://www.instagram.com/", "").replace("@", "").strip("/")
        for u in usuarios
    ]

    try:
        print(f"   [IG] Consultando perfiles de Instagram: {usuarios_limpios}...")
        client = ApifyClient(token)
        run_input = {
            "username": usuarios_limpios,
            "resultsLimit": posts_por_perfil,
        }
        run = client.actor("apify/instagram-post-scraper").call(run_input=run_input)
        posteos = []
        for item in client.dataset(run.default_dataset_id).iterate_items():
            posteos.append({
                "usuario": item.get("ownerUsername", ""),
                "texto": item.get("caption", ""),
            })
        print(f"   [IG OK] Se obtuvieron {len(posteos)} posteos de Instagram.")
        return posteos
    except Exception as e:
        print(f"   [AVISO IG] Error consultando Apify, se continúa solo con webs: {e}")
        return []


def procesar_todo_con_gemini(texto_webs: str, posteos_ig: List[dict]) -> List[dict]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Falta configurar GEMINI_API_KEY en Settings > Secrets > Actions.")

    if not texto_webs.strip() and not posteos_ig:
        print("   [AVISO] No se recolectó contenido nuevo de ninguna fuente.")
        return []

    client = genai.Client(api_key=api_key, http_options={"timeout": 90000})
    fecha_actual = datetime.now().strftime("%Y-%m-%d")

    contenido = [
        f"""
        Sos un sistema de extracción y estructuración de datos culturales de Buenos Aires y CABA.
        La fecha actual de referencia es {fecha_actual}.
        Vas a recibir información de páginas web culturales y posteos de Instagram.

        Reglas obligatorias:
        - Extraé todos los eventos culturales, ferias, muestras o conciertos vigentes o próximos (desde {fecha_actual} en adelante) que aparezcan en las fuentes entregadas. Ignorá sorteos, saludos o eventos ya finalizados.
        - Si un evento abarca varios días o toda la semana y sigue vigente desde hoy ({fecha_actual}) en adelante (aunque haya empezado días atrás), poné en 'fecha' la fecha de hoy ({fecha_actual}) o el próximo día de función, y aclaralo en 'fechaTexto'.
        - Descartá eventos que no tengan una sede única y específica (por ejemplo, si dicen "distintos espacios" o "más de 15 sedes").
        - Descartá eventos realizados en el Estadio Monumental / River Plate.
        - Si un evento es pago, incluí el enlace externo de compra en 'urlCompra' (si es en Movistar Arena, usá https://www.movistararena.com.ar/shows; si es en Ciudad Cultural Konex, usá https://www.cckonex.org/agenda/; si no aparece enlace directo a ticketera en la fuente, usá https://turismo.buenosaires.gob.ar/es/eventos).
        - Incluí siempre la dirección con calle y altura entre paréntesis en el campo 'lugar' cuando esté disponible.
        - Inferí correctamente la 'zona' (Zona Oeste, Zona Sur, Zona Norte o CABA) según la localidad o barrio (ej. Mercedes y General Las Heras pertenecen a Zona Oeste).
        - Asigná una de las 5 categorías permitidas.
        - Formateá 'fecha' como YYYY-MM-DD.
        - No dupliques eventos si aparecen repetidos entre fuentes.
        """
    ]

    if texto_webs.strip():
        contenido.append(f"\n=== CONTENIDO DE PÁGINAS WEB ===\n{texto_webs}")

    for i, post in enumerate(posteos_ig, start=1):
        if post.get("texto"):
            contenido.append(
                f"\n=== POST INSTAGRAM #{i} (@{post['usuario']}) ===\nTexto: {post['texto'][:1500]}\n"
            )

    modelos_a_probar = [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
    ]
    response = None

    for intento in range(1, 3):
        for modelo in modelos_a_probar:
            try:
                print(f"   [IA] Intento {intento} - Analizando con {modelo}...")
                response = client.models.generate_content(
                    model=modelo,
                    contents=contenido,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=ListaEventos,
                        temperature=0.1,
                    ),
                )
                break
            except Exception as e:
                print(f"   [AVISO IA] {modelo} falló ({e}), probando siguiente...")
        if response is not None:
            break
        print("   [ESPERA] Reintentando en 10 segundos...")
        time.sleep(10)

    if response is None:
        raise RuntimeError("No se pudo obtener respuesta de Gemini tras los reintentos.")

    resultado = json.loads(response.text)
    eventos_raw = resultado.get("eventos", [])
    print(f"   [IA OK] Gemini detectó {len(eventos_raw)} eventos en total:")
    for ev in eventos_raw:
        print(f"      -> {ev.get('fecha')} | {ev.get('titulo')} | {ev.get('lugar')}")
    return eventos_raw


PALABRAS_VACIAS = {
    "de", "del", "la", "las", "el", "los", "en", "y", "e", "a", "al",
    "por", "para", "con", "sin", "un", "una", "unos", "unas", "edicion",
    "festival", "feria", "fiesta", "ciclo", "show", "encuentro", "evento",
    "caba", "buenos", "aires"
}


def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFD", (texto or "").lower().strip())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", texto)


def normalizar_lugar_base(lugar: str, localidad: str = "") -> str:
    base = (lugar or "").split("(")[0]
    base = re.sub(r"\b(c\.?\s*c\.?|c\.c)\b", "centro cultural", base.lower())
    base_norm = normalizar_texto(base)
    if localidad:
        loc_norm = normalizar_texto(localidad)
        base_norm = re.sub(rf",?\s*{re.escape(loc_norm)}$", "", base_norm)
    else:
        base_norm = base_norm.split(",")[0]
    return re.sub(r"[^a-z0-9\s]", " ", base_norm).strip()


def tokens_clave_titulo(titulo: str) -> set[str]:
    limpio = re.sub(r"[^a-z0-9\s]", " ", normalizar_texto(titulo))
    return {
        tok for tok in limpio.split()
        if len(tok) > 2 and tok not in PALABRAS_VACIAS and not tok.isdigit()
    }


def son_mismo_evento(ev_a: dict, ev_b: dict) -> bool:
    fecha_a = ev_a.get("fecha", "")
    fecha_b = ev_b.get("fecha", "")
    if not fecha_a or fecha_a != fecha_b:
        return False

    loc_a = normalizar_texto(ev_a.get("localidad", ""))
    loc_b = normalizar_texto(ev_b.get("localidad", ""))
    # Solo descartamos coincidencia si ambos tienen localidad distinta y ninguno es "caba" genérico
    if loc_a and loc_b and loc_a != loc_b and "caba" not in (loc_a, loc_b):
        return False

    lugar_a = normalizar_lugar_base(ev_a.get("lugar", ""), ev_a.get("localidad", ""))
    lugar_b = normalizar_lugar_base(ev_b.get("lugar", ""), ev_b.get("localidad", ""))
    mismo_lugar = bool(
        lugar_a and lugar_b and (lugar_a == lugar_b or lugar_a in lugar_b or lugar_b in lugar_a)
    )

    tok_a = tokens_clave_titulo(ev_a.get("titulo", ""))
    tok_b = tokens_clave_titulo(ev_b.get("titulo", ""))
    interseccion = tok_a & tok_b

    if mismo_lugar and len(interseccion) >= 1:
        return True

    if len(interseccion) >= 2:
        return True

    return False


def puntaje_completitud(ev: dict) -> int:
    puntaje = len((ev.get("descripcion") or ""))
    if ev.get("urlCompra"):
        puntaje += 100
    if ev.get("urlReserva"):
        puntaje += 100
    if ev.get("fechaTexto"):
        puntaje += 30
    return puntaje


def es_evento_valido(ev: dict) -> bool:
    lugar = normalizar_texto(ev.get("lugar", ""))
    titulo = normalizar_texto(ev.get("titulo", ""))
    precio = normalizar_texto(ev.get("precio", ""))
    url_compra = (ev.get("urlCompra") or "").strip()

    if not lugar or not titulo:
        return False

    patrones_invalidos = [
        "distintos espacios",
        "distintos puntos",
        "varios espacios",
        "varias sedes",
        "mas de 15 sedes",
        "playas y pista",
        "playon municipal, teatro",
    ]
    if any(p in lugar for p in patrones_invalidos):
        return False

    if "monumental" in lugar or "river plate" in lugar or "cancha de river" in lugar:
        return False

    if "movistar arena" in lugar and not url_compra:
        ev["urlCompra"] = "https://www.movistararena.com.ar/shows"
        url_compra = ev["urlCompra"]
    elif "konex" in lugar and not url_compra and "gratuito" not in precio:
        ev["urlCompra"] = "https://www.cckonex.org/agenda/"
        url_compra = ev["urlCompra"]

    es_gratis = any(k in precio for k in ["gratuito", "entrada libre", "consumicion"])
    if not es_gratis and not url_compra.startswith("http"):
        ev["urlCompra"] = "https://turismo.buenosaires.gob.ar/es/eventos"

    return True


def actualizar_json_historico(nuevos_eventos: List[dict], ruta_json: str = "eventos.json") -> List[dict]:
    archivo = Path(ruta_json)
    existentes = []
    if archivo.exists():
        try:
            contenido_actual = archivo.read_text(encoding="utf-8").strip()
            if contenido_actual:
                existentes = json.loads(contenido_actual)
        except Exception:
            existentes = []

    fecha_hoy = datetime.now().strftime("%Y-%m-%d")

    vigentes = [
        ev for ev in existentes
        if isinstance(ev, dict) and ev.get("fecha", "") >= fecha_hoy and es_evento_valido(ev)
    ]

    combinados: List[dict] = []
    for ev in vigentes:
        duplicado_idx = next((i for i, actual in enumerate(combinados) if son_mismo_evento(actual, ev)), None)
        if duplicado_idx is None:
            combinados.append(ev)
        elif puntaje_completitud(ev) > puntaje_completitud(combinados[duplicado_idx]):
            combinados[duplicado_idx] = ev

    agregados = 0
    for ev in nuevos_eventos:
        if not isinstance(ev, dict):
            continue
        if ev.get("fecha", "") < fecha_hoy:
            print(f"   [DESCARTADO FECHA] {ev.get('titulo')} ({ev.get('fecha')} < {fecha_hoy})")
            continue
        if not es_evento_valido(ev):
            print(f"   [DESCARTADO FILTRO] {ev.get('titulo')} ({ev.get('lugar')})")
            continue

        duplicado_idx = next((i for i, actual in enumerate(combinados) if son_mismo_evento(actual, ev)), None)
        if duplicado_idx is None:
            combinados.append(ev)
            agregados += 1
        elif puntaje_completitud(ev) > puntaje_completitud(combinados[duplicado_idx]):
            combinados[duplicado_idx] = ev

    combinados.sort(key=lambda e: e.get("fecha", "9999-12-31"))
    for idx, ev in enumerate(combinados, start=1):
        ev["id"] = idx

    archivo.write_text(json.dumps(combinados, ensure_ascii=False, indent=4), encoding="utf-8")
    print(f"[OK] Se agregaron {agregados} eventos nuevos. Total vigentes: {len(combinados)}.")
    return combinados


if __name__ == "__main__":
    print("0. Cargando fuentes desde fuentes.json...")
    paginas_web, perfiles_ig = cargar_fuentes("fuentes.json")

    print("1. Recolectando datos de páginas web...")
    datos_web = recolectar_paginas_web(paginas_web)

    print("2. Recolectando datos de perfiles de Instagram...")
    datos_ig = recolectar_instagrams(perfiles_ig, posts_por_perfil=3)

    print("3. Estructurando toda la información con Gemini AI...")
    eventos_detectados = procesar_todo_con_gemini(datos_web, datos_ig)

    print("4. Actualizando eventos.json automáticamente...")
    actualizar_json_historico(eventos_detectados, "eventos.json")
