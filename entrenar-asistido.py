import torch
import torch.nn as nn
import torch.optim as optim
import time
from modelo import RedSumadora

def obtener_tiempo_ms():
    # Retorna el tiempo actual del sistema en milisegundos
    return time.time_ns() // 1_000_000

def main():
    t_anterior = obtener_tiempo_ms()
    modelo = RedSumadora()
    try:
        modelo.load_state_dict(torch.load("modelo_suma.pth", weights_only=True))
    except FileNotFoundError:
        print(f"[{obtener_tiempo_ms() - t_anterior} ms]🤖 Inicializando modelo en blanco...")

    t_anterior = obtener_tiempo_ms()
    funcion_error = nn.MSELoss()
    # Usamos un "Learning Rate" (lr) más alto para que aprenda más rápido con pocos ejemplos humanos
    optimizador = optim.Adam(modelo.parameters(), lr=0.1)
    print(f"[{obtener_tiempo_ms() - t_anterior} ms] Sistema listo para el aprendizaje continuo.")
    print("Escribe 'guardar' en cualquier momento para salvar el progreso actual y salir.")
    print("-------------------------------------------------------------------------")

    while True:
        t_inicio_bucle = obtener_tiempo_ms()
        entrada = input(f"\n[{t_inicio_bucle - t_anterior} ms] Introduce dos números separados por espacio: ")
        t_anterior = obtener_tiempo_ms()

        if entrada.lower() == 'guardar':
            torch.save(modelo.state_dict(), "modelo_suma.pth")
            print(f"[{obtener_tiempo_ms() - t_anterior} ms] ¡Cerebro guardado con éxito en 'modelo_suma.pth'! Adiós.")
            break

        try:
            partes = entrada.split()
            if len(partes) != 2:
                print(f"[{obtener_tiempo_ms() - t_anterior} ms] Error: Debes introducir exactamente DOS números.")
                t_anterior = obtener_tiempo_ms()
                continue

            num1 = float(partes[0])
            num2 = float(partes[1])
            
            t_prediccion = obtener_tiempo_ms()
            # 1. PASO ADELANTE (Inferencia preliminar de la IA)
            datos_ia = torch.tensor([[num1, num2]], dtype=torch.float32)
            
            # Usamos un clon temporal para la predicción sin romper los gradientes
            modelo.eval()
            with torch.no_grad():
                prediccion_inicial = modelo(datos_ia).item()

            
            print(f"[{t_prediccion - t_anterior} ms] 🤖 IA dice: El resultado aproximado es {prediccion_inicial:.2f}")
            t_anterior = obtener_tiempo_ms()
            modelo.train() # Volvemos a modo entrenamiento

            # 2. ESPERAR RESPUESTA HUMANA (Retroalimentación)
            respuesta_correcta = input(f"[{obtener_tiempo_ms() - t_anterior} ms] 🧑‍🏫 ¿Cuál es el resultado real matemático?: ")
            t_anterior = obtener_tiempo_ms()

            real = float(respuesta_correcta)
            Y_real = torch.tensor([[real]], dtype=torch.float32)

            # 3. ENTRENAMIENTO EN TIEMPO REAL (Ajustar pesos en base al error humano)
            # Hacemos que repita el ajuste 10 veces rápidas sobre este mismo dato para que "fije" el conocimiento
            t_entrenado = obtener_tiempo_ms()
            for _ in range(10):
                prediccion = modelo(datos_ia)
                error = funcion_error(prediccion, Y_real)
                
                optimizador.zero_grad()
                error.backward()
                optimizador.step()

            print(f"[{t_entrenado - t_anterior} ms] ✅ ¡Entrenado! Error reducido a: {error.item():.4f}")
            t_anterior = obtener_tiempo_ms()

        except ValueError:
            print(f"[{obtener_tiempo_ms() - t_anterior} ms] Entrada inválida. Por favor usa números válidos.")
            t_anterior = obtener_tiempo_ms()

if __name__ == "__main__":
    main()
