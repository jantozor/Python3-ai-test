import torch
import torch.nn as nn

class RedSumadora(nn.Module):
    def __init__(self):
        super(RedSumadora, self).__init__()
        # Entrada: 2 números. Capa oculta: 4 neuronas. Salida: 1 número.
        self.capa_oculta = nn.Linear(2, 4)
        self.capa_salida = nn.Linear(4, 1)

    def forward(self, x):
        # Aplicamos la función de activación ReLU en la capa intermedia
        x = torch.relu(self.capa_oculta(x))
        x = self.capa_salida(x)
        return x
