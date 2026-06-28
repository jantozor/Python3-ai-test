import torch
import torch.nn as nn
import torch.optim as optim
# Importamos la estructura de nuestra IA desde el archivo modelo.py
from modelo import RedSumadora 

print("1. Creando datos de entrenamiento...")
# Generamos 2000 pares de números aleatorios entre 0 y 100
X_entrenamiento = torch.rand(2000, 2) * 100 
Y_real = X_entrenamiento.sum(dim=1, keepdim=True)

print("2. Inicializando la red neuronal...")
modelo = RedSumadora()
funcion_error = nn.MSELoss() 
optimizador = optim.Adam(modelo.parameters(), lr=0.01)

print("3. Entrenando a la IA (Por favor, espera)...")
epocas = 600
for epoca in range(epocas):
    prediccion = modelo(X_entrenamiento)
    error = funcion_error(prediccion, Y_real)
    
    optimizador.zero_grad()
    error.backward()
    optimizador.step()

    if (epoca + 1) % 100 == 0:
        print(f"   Época {epoca+1}/{epocas} - Error: {error.item():.4f}")

# --- AQUÍ GUARDAMOS EL MODELO ---
ruta_guardado = "modelo_suma.pth"
torch.save(modelo.state_dict(), ruta_guardado)
print(f"\n¡Entrenamiento completado! El cerebro de la IA se guardó en: '{ruta_guardado}'")
