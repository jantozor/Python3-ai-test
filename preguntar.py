import torch
import time
from modelo import RedSumadora

def obtener_tiempo_ms():
    return time.time_ns() // 1_000

def main():
    t_anterior = obtener_tiempo_ms()
    modelo = RedSumadora()
    
    try:
        modelo.load_state_dict(torch.load("modelo_suma.pth", weights_only=True))
        modelo.eval()
        print(f"[{obtener_tiempo_ms() - t_anterior} ms] ¡Cerebro de la IA cargado correctamente!")
        t_anterior = obtener_tiempo_ms()
    except FileNotFoundError:
        print(f"[{obtener_tiempo_ms() - t_anterior} ms] Error: No se encontró 'modelo_suma.pth'. Ejecuta primero entrenar.py.")
        return

    while True:
        entrada = input(f"\n[{obtener_tiempo_ms() - t_anterior} ms] Escribe dos números para la IA (o 'salir'): ")
        t_anterior = obtener_tiempo_ms()

        if entrada.lower() == 'salir':
            print(f"[{obtener_tiempo_ms() - t_anterior} ms] ¡Adiós!")
            break

        try:
            partes = entrada.split()
            if len(partes) != 2:
                print(f"[{obtener_tiempo_ms() - t_anterior} ms] Introduce exactamente DOS números.")
                t_anterior = obtener_tiempo_ms()
                continue

            num1 = float(partes[0])
            num2 = float(partes[1])
            
            t_inferencia = obtener_tiempo_ms()

            datos_ia = torch.tensor([[num1, num2]], dtype=torch.float32)
            
            with torch.no_grad():
                resultado_ia = modelo(datos_ia).item()
            
            print(f"[{t_inferencia - t_anterior} ms] 🤖 Predicción de la IA: {resultado_ia:.4f}")
            t_anterior = obtener_tiempo_ms()
            resultado_real = num1 + num2
            print(f"{obtener_tiempo_ms() - t_anterior} ms] Resultado Matemático Real: {resultado_real:.4f}")
            t_anterior = obtener_tiempo_ms()
        except ValueError:
            print(f"[{obtener_tiempo_ms() - t_anterior} ms] Por favor introduce solo números.")
            t_anterior = obtener_tiempo_ms()

if __name__ == "__main__":
	main()