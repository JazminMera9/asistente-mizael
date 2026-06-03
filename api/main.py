from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import re
from datetime import datetime, timedelta, timezone
from typing import List

app = FastAPI()

# 1. Cargar el modelo SVM
try:
    modelo = joblib.load('modelo/clasificador_svm.pkl')
    print("✅ Modelo cargado correctamente")
except:
    print("⚠️ Error: No se encontró el modelo en 'modelo/clasificador_svm.pkl'")
    modelo = None


# --- Modelos de Datos Pydantic ---

class Mensaje(BaseModel):
    texto: str

class RegistroGasto(BaseModel):
    """Estructura para recibir los gastos individuales enviados por n8n"""
    monto: float

class ContenedorGastos(BaseModel):
    """Contenedor que agrupa la lista de gastos desde el nodo Code de n8n"""
    gastos: List[RegistroGasto]


# --- Funciones de Extracción (NLP / Regex) ---

def extraer_monto(texto):
    """Extrae montos de dinero del texto"""
    texto = texto.lower()
    patron_mil = re.search(r'(\d+)\s*mil', texto)
    if patron_mil:
        return int(patron_mil.group(1)) * 1000
    patron_millon = re.search(r'(\d+)\s*(millon|millones)', texto)
    if patron_millon:
        return int(patron_millon.group(1)) * 1000000
    numeros = re.findall(r'\d+', texto)
    if numeros:
        return int(numeros[0])
    return None


def tiene_hora_definida(texto):
    """Detecta si el texto especifica una hora"""
    texto = texto.lower()
    patrones_hora = [
        r'a las\s*\d{1,2}',
        r'\d{1,2}:\d{2}',
        r'\d{1,2}\s*(am|pm)'
    ]
    for patron in patrones_hora:
        if re.search(patron, texto):
            return True
    return False


def extraer_fecha(texto):
    """
    Extrae fecha y hora para el calendario (UTC-5)
    Retorna: {inicio, fin, es_todo_el_dia}
    """
    texto = texto.lower()
    tz_colombia = timezone(timedelta(hours=-5))
    hoy = datetime.now(tz_colombia)
    
    # Detectar si tiene hora definida
    tiene_hora = tiene_hora_definida(texto)
    
    if not tiene_hora:
        # =============================================
        # EVENTO DE TODO EL DÍA (sin hora específica)
        # =============================================
        fecha_base = hoy
        
        # Caso: "mañana"
        if re.search(r'\bmañana\b', texto):
            fecha_base = hoy + timedelta(days=1)
        # Caso: "pasado mañana"
        elif re.search(r'\bpasadomañana\b|\bpasadomanana\b', texto):
            fecha_base = hoy + timedelta(days=2)
        # Caso: "hoy"
        elif re.search(r'\bhoy\b', texto):
            fecha_base = hoy
        else:
            # Días de la semana
            dias_semana = {
                'lunes': 0, 'martes': 1, 'miércoles': 2, 'miercoles': 2,
                'jueves': 3, 'viernes': 4, 'sábado': 5, 'sabado': 5, 'domingo': 6
            }
            dia_encontrado = False
            for dia, num in dias_semana.items():
                if re.search(rf'\b{dia}\b', texto):
                    dias_para_sumar = (num - hoy.weekday()) % 7
                    if dias_para_sumar == 0:
                        dias_para_sumar = 7
                    fecha_base = hoy + timedelta(days=dias_para_sumar)
                    dia_encontrado = True
                    break
            
            # Día específico: "15 de junio" (solo si no se encontró día de semana)
            if not dia_encontrado:
                patron_dia_mes = re.search(r'(\d{1,2})\s+de\s+(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)', texto)
                if patron_dia_mes:
                    dia = int(patron_dia_mes.group(1))
                    meses = {
                        'enero': 1, 'febrero': 2, 'marzo': 3, 'abril': 4,
                        'mayo': 5, 'junio': 6, 'julio': 7, 'agosto': 8,
                        'septiembre': 9, 'octubre': 10, 'noviembre': 11, 'diciembre': 12
                    }
                    mes = meses[patron_dia_mes.group(2)]
                    año = hoy.year
                    if mes < hoy.month:
                        año += 1
                    fecha_base = datetime(año, mes, dia, tzinfo=tz_colombia)
        
        # Para evento de todo el día, usamos la fecha a las 00:00
        fecha_inicio = fecha_base.replace(hour=0, minute=0, second=0, microsecond=0)
        # Fin del día (23:59:59)
        fecha_fin = fecha_base.replace(hour=23, minute=59, second=59, microsecond=999999)
        
        return {
            "inicio": fecha_inicio.isoformat(),
            "fin": fecha_fin.isoformat(),
            "es_todo_el_dia": True
        }
    
    else:
        # =============================================
        # EVENTO CON HORA DEFINIDA
        # =============================================
        hora = 9  # Por defecto: 9 AM
        minutos = 0
        
        # Patrón: "a las 3pm", "a las 15:30", "a las 5:00pm"
        patron_hora = re.search(r'a las\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?', texto)
        if patron_hora:
            hora_ext = int(patron_hora.group(1))
            if patron_hora.group(2):
                minutos = int(patron_hora.group(2))
            if patron_hora.group(3) == 'pm' and hora_ext < 12:
                hora_ext += 12
            elif patron_hora.group(3) == 'am' and hora_ext == 12:
                hora_ext = 0
            hora = hora_ext
        else:
            # Intento simple "a las 3" (asumimos AM)
            patron_hora_simple = re.search(r'a las\s*(\d{1,2})', texto)
            if patron_hora_simple:
                hora = int(patron_hora_simple.group(1))

        # Extraer fecha base
        fecha_base = hoy
        
        if re.search(r'\bmañana\b', texto):
            fecha_base = hoy + timedelta(days=1)
        elif re.search(r'\bpasadomañana\b|\bpasadomanana\b', texto):
            fecha_base = hoy + timedelta(days=2)
        elif re.search(r'\bhoy\b', texto):
            fecha_base = hoy
        else:
            dias_semana = {
                'lunes': 0, 'martes': 1, 'miércoles': 2, 'miercoles': 2,
                'jueves': 3, 'viernes': 4, 'sábado': 5, 'sabado': 5, 'domingo': 6
            }
            dia_encontrado = False
            for dia, num in dias_semana.items():
                if re.search(rf'\b{dia}\b', texto):
                    dias_para_sumar = (num - hoy.weekday()) % 7
                    if dias_para_sumar == 0:
                        dias_para_sumar = 7
                    fecha_base = hoy + timedelta(days=dias_para_sumar)
                    dia_encontrado = True
                    break
            
            if not dia_encontrado:
                patron_dia_mes = re.search(r'(\d{1,2})\s+de\s+(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)', texto)
                if patron_dia_mes:
                    dia = int(patron_dia_mes.group(1))
                    meses = {
                        'enero': 1, 'febrero': 2, 'marzo': 3, 'abril': 4,
                        'mayo': 5, 'junio': 6, 'julio': 7, 'agosto': 8,
                        'septiembre': 9, 'octubre': 10, 'noviembre': 11, 'diciembre': 12
                    }
                    mes = meses[patron_dia_mes.group(2)]
                    año = hoy.year
                    if mes < hoy.month:
                        año += 1
                    fecha_base = datetime(año, mes, dia, tzinfo=tz_colombia)

        fecha_inicio = fecha_base.replace(hour=hora, minute=minutos, second=0, microsecond=0)
        fecha_fin = fecha_inicio + timedelta(hours=1)

        return {
            "inicio": fecha_inicio.isoformat(),
            "fin": fecha_fin.isoformat(),
            "es_todo_el_dia": False
        }


# --- Endpoints ---

@app.post("/clasificar")
def clasificar(mensaje: Mensaje):
    if not mensaje.texto.strip():
        raise HTTPException(status_code=400, detail="Texto vacío")

    if modelo is None:
        raise HTTPException(status_code=500, detail="Modelo no cargado")

    categoria = modelo.predict([mensaje.texto])[0]
    monto = extraer_monto(mensaje.texto)
    fecha_inicio = None
    fecha_fin = None
    es_todo_el_dia = None
    
    cat_calendario = ["evento", "tarea", "trabajo", "recordatorio"]
    
    if categoria in cat_calendario:
        fechas = extraer_fecha(mensaje.texto)
        fecha_inicio = fechas["inicio"]
        fecha_fin = fechas["fin"]
        es_todo_el_dia = fechas["es_todo_el_dia"]

    return {
        "texto_original": mensaje.texto,
        "categoria": categoria,
        "monto": monto,
        "fecha_inicio": fecha_inicio,
        "fecha_fin": fecha_fin,
        "es_todo_el_dia": es_todo_el_dia
    }


@app.post("/analizar_gastos")
def analizar_gastos(data: ContenedorGastos):
    """ Endpoint analítico e inteligente acoplado con el nodo Code de n8n"""
    gastos = data.gastos
    
    if not gastos:
        return {
            "mensaje_analisis": "📊 *RESUMEN FINANCIERO SEMANAL* 📊\n\nHola Jazmin, esta semana no registraste ningún gasto. ¡Excelente control financiero! 💳"
        }
    
    # Extraemos solo los montos numéricos válidos
    valores = [g.monto for g in gastos if g.monto is not None]
    
    if not valores:
        total = 0
        cantidad = 0
        promedio = 0
    else:
        total = sum(valores)
        cantidad = len(valores)
        promedio = total / cantidad

    # Lógica de Inteligencia de Negocios / Alertas analíticas
    if total > 200000:
        alerta = "⚠️ *Alerta:* Tus gastos semanales están elevados. Intenta recortar 'gastos hormiga' los próximos días."
    elif total > 100000:
        alerta = "👍 *Buen trabajo:* Calificación saludable. Tus finanzas se mantienen estables dentro de lo estimado."
    else:
        alerta = "🎉 *¡Felicitaciones!:* Tuviste una semana de ahorro increíble. ¡Sigue así, vas por muy buen camino!"

    mensaje_completo = f"""📊 *RESUMEN FINANCIERO SEMANAL* 📊

Hola Jazmin, aquí tienes el análisis de tus finanzas de los últimos 7 días:

💰 *Total Gastado:* ${total:,.0f} COP
🧾 *Número de compras:* {cantidad}
🍔 *Gasto Promedio:* ${promedio:,.0f} COP

💡 *Análisis del Asistente:*
{alerta}"""
    
    return {
        "mensaje_analisis": mensaje_completo
    }


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)