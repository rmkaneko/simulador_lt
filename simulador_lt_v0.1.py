import requests
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from tabulate import tabulate
from collections import Counter
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class LotofacilHybridModel:
    def __init__(self):
        self.rf_model = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            n_jobs=-1,
            random_state=42
        )
        self.mlp_model = MLPRegressor(
            hidden_layer_sizes=(50, 25),
            max_iter=500,
            random_state=42
        )
        self.scaler = StandardScaler()
    
    def fit(self, X, y):
        print("Treinando Random Forest...")
        self.rf_model.fit(X, y)
        
        print("Treinando MLP...")
        X_scaled = self.scaler.fit_transform(X)
        self.mlp_model.fit(X_scaled, y)
    
    def predict(self, X):
        X_scaled = self.scaler.transform(X)
        rf_pred = self.rf_model.predict(X)
        mlp_pred = self.mlp_model.predict(X_scaled)
        return np.round(0.6 * rf_pred + 0.4 * mlp_pred)

def is_prime(n):
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    for i in range(3, int(np.sqrt(n)) + 1, 2):
        if n % i == 0:
            return False
    return True

def is_fibonacci(n):
    def is_perfect_square(x):
        sqrt = int(np.sqrt(x))
        return sqrt * sqrt == x
    return is_perfect_square(5 * n * n + 4) or is_perfect_square(5 * n * n - 4)

PRIMOS = set(n for n in range(1, 26) if is_prime(n))
FIBONACCI = set(n for n in range(1, 26) if is_fibonacci(n))

def get_lotofacil_data():
    print("Buscando dados da API...")
    try:
        url = "https://loteriascaixa-api.herokuapp.com/api/lotofacil/"
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
    except Exception as e:
        print(f"Erro ao acessar a API: {str(e)}")
        return None, None
    
    concursos = []
    numeros_concursos = []
    
    print("Processando dados dos concursos...")
    for concurso in reversed(data):
        dezenas = [int(d) for d in concurso['dezenasOrdemSorteio']]
        concursos.append(dezenas)
        numeros_concursos.append(concurso['concurso'])
    
    return concursos, numeros_concursos

def create_features(numbers, historico=None):
    n_pares = sum(1 for n in numbers if n % 2 == 0)
    features = [
        n_pares,
        len(numbers) - n_pares,
        len(set(numbers) & PRIMOS),
        len(set(numbers) & FIBONACCI)
    ]
    
    quadrantes = [0] * 4
    for n in numbers:
        quadrantes[min(3, (n-1) // 6)] += 1
    features.extend(quadrantes)
    
    if historico is not None and len(historico) > 0:
        ultimos_jogos = historico[-30:] if len(historico) >= 30 else historico
        freq_historica = Counter([n for c in ultimos_jogos for n in c])
        
        if len(ultimos_jogos) > 0:
            freq_media = sum(freq_historica.values()) / (25 * len(ultimos_jogos))
            freq_escolhidos = sum(freq_historica.get(n, 0) for n in numbers) / len(numbers)
            features.append(freq_escolhidos - freq_media)
        else:
            features.append(0)
    else:
        features.append(0)
    
    features.extend(sorted(numbers) + [0] * (18 - len(numbers)))
    
    return features

def train_hybrid_model(concursos):
    if len(concursos) < 2:
        raise ValueError("Número insuficiente de concursos para treino")
    
    train_size = int(len(concursos) * 0.8)
    historico_treino = concursos[:train_size]
    
    print("Preparando dados de treino...")
    X, y = [], []
    for i in tqdm(range(len(historico_treino)-1)):
        historico_atual = historico_treino[:i] if i > 0 else []
        X.append(create_features(historico_treino[i], historico_atual))
        y.append(historico_treino[i+1])
    
    if not X or not y:
        raise ValueError("Não foi possível gerar dados de treino suficientes")
    
    model = LotofacilHybridModel()
    model.fit(np.array(X), np.array(y))
    
    return model

def generate_palpites(n_palpites, n_dezenas, model, ultimos_concursos, historico_concursos):
    print(f"\nGerando {n_palpites} palpites com {n_dezenas} dezenas cada...")
    palpites = []
    todos_numeros = list(range(1, 26))
    
    # Calcular frequências históricas
    freq_numeros = Counter([n for c in historico_concursos[-50:] for n in c])
    total_jogos = len(historico_concursos[-50:])
    prob_numeros = {num: freq/total_jogos for num, freq in freq_numeros.items()}
    
    # Aumentar significativamente o número de tentativas
    tentativas_maximas = n_palpites * 100  # 100 tentativas por palpite desejado
    tentativas = 0
    
    while len(palpites) < n_palpites and tentativas < tentativas_maximas:
        tentativas += 1
        
        # Variar a estratégia de geração do palpite base
        if tentativas % 3 == 0:
            # Estratégia 1: Totalmente aleatório
            palpite_base = sorted(np.random.choice(todos_numeros, size=n_dezenas, replace=False))
        elif tentativas % 3 == 1:
            # Estratégia 2: Baseada em frequência histórica
            nums_prob = [(num, prob) for num, prob in prob_numeros.items()]
            nums_prob.sort(key=lambda x: x[1], reverse=True)
            nums_frequentes = [num for num, _ in nums_prob[:n_dezenas+5]]
            palpite_base = sorted(np.random.choice(nums_frequentes, size=n_dezenas, replace=False))
        else:
            # Estratégia 3: Mistura de números frequentes e aleatórios
            nums_prob = [(num, prob) for num, prob in prob_numeros.items()]
            nums_prob.sort(key=lambda x: x[1], reverse=True)
            n_freq = n_dezenas // 2
            nums_frequentes = [num for num, _ in nums_prob[:n_freq]]
            nums_restantes = [num for num in todos_numeros if num not in nums_frequentes]
            palpite_base = sorted(
                list(np.random.choice(nums_frequentes, size=n_freq, replace=False)) +
                list(np.random.choice(nums_restantes, size=n_dezenas-n_freq, replace=False))
            )
        
        features = create_features(palpite_base, historico_concursos[-30:])
        predicao = model.predict([features])[0]
        
        # Criar lista de tuplas (número, probabilidade) para todos os números possíveis
        numeros_prob = []
        for num in range(1, 26):
            # Combinar previsão do modelo com frequência histórica
            pred_prob = 1 / (1 + abs(num - np.mean([x for x in predicao if 1 <= x <= 25])))
            hist_prob = prob_numeros.get(num, 0)
            
            # Ajustar os pesos conforme o número de tentativas
            if tentativas < tentativas_maximas // 3:
                peso_pred = 0.7
            elif tentativas < tentativas_maximas * 2 // 3:
                peso_pred = 0.5
            else:
                peso_pred = 0.3
                
            prob_combinada = peso_pred * pred_prob + (1 - peso_pred) * hist_prob
            numeros_prob.append((num, prob_combinada))
        
        # Ordenar por probabilidade e selecionar os n_dezenas números mais prováveis
        numeros_prob.sort(key=lambda x: x[1], reverse=True)
        palpite_final = []
        
        # Garantir números únicos
        i = 0
        while len(palpite_final) < n_dezenas and i < len(numeros_prob):
            num = numeros_prob[i][0]
            if num not in palpite_final:
                palpite_final.append(num)
            i += 1
        
        palpite_final.sort()
        
        # Verificar se o palpite é único
        if palpite_final not in palpites:
            palpites.append(palpite_final)
            
            # Mostrar progresso
            if len(palpites) % max(1, n_palpites // 10) == 0:
                print(f"Progresso: {len(palpites)}/{n_palpites} palpites gerados")
    
    if len(palpites) < n_palpites:
        print(f"\nAviso: Foram gerados apenas {len(palpites)} palpites únicos após {tentativas} tentativas.")
    else:
        print(f"\nSucesso: Todos os {n_palpites} palpites foram gerados!")
    
    return palpites


def analisar_palpite(palpite, ultimos_concursos, historico_concursos):
    n_pares = sum(1 for n in palpite if n % 2 == 0)
    set_palpite = set(palpite)
    
    return {
        'palpite': ' '.join(f'{n:02d}' for n in palpite),
        'pares': n_pares,
        'impares': len(palpite) - n_pares,
        'primos': len(set_palpite & PRIMOS),
        'fibonacci': len(set_palpite & FIBONACCI),
        'acertos_ultimo': len(set_palpite & set(ultimos_concursos[-1])),
        'acertos_penultimo': len(set_palpite & set(ultimos_concursos[-2])),
        'historico_11': sum(1 for c in historico_concursos if len(set_palpite & set(c)) >= 11),
        'historico_12': sum(1 for c in historico_concursos if len(set_palpite & set(c)) >= 12),
        'historico_13': sum(1 for c in historico_concursos if len(set_palpite & set(c)) >= 13),
        'historico_14': sum(1 for c in historico_concursos if len(set_palpite & set(c)) >= 14),
        'historico_15': sum(1 for c in historico_concursos if len(set_palpite & set(c)) == 15)
    }

def simular_lotofacil():
    concursos, numeros_concursos = get_lotofacil_data()
    if not concursos:
        print("Não foi possível obter os dados. Tente novamente mais tarde.")
        return
    
    print("\nÚltimos Concursos:")
    print("-" * 80)
    for i in [-2, -1]:
        print(f"Concurso {numeros_concursos[i]}: {' '.join(f'{n:02d}' for n in sorted(concursos[i]))}")
    print("-" * 80)
    
    try:
        n_dezenas = int(input("\nQuantas dezenas por palpite (15-18)? "))
        if not 15 <= n_dezenas <= 18:
            print("Número de dezenas deve estar entre 15 e 18.")
            return
        
        n_palpites = int(input("Quantos palpites você deseja gerar? "))
        if n_palpites <= 0:
            print("Número de palpites deve ser positivo.")
            return
    except ValueError:
        print("Por favor, insira números válidos.")
        return
    
    model = train_hybrid_model(concursos)
    palpites = generate_palpites(n_palpites, n_dezenas, model, concursos[-2:], concursos[:-2])
    
    print("\nAnalisando palpites...")
    resultados = []
    for palpite in tqdm(palpites):
        analise = analisar_palpite(palpite, concursos[-2:], concursos[:-2])
        resultados.append(analise)
    
    df = pd.DataFrame(resultados).rename(columns={
        'palpite': 'Palpite',
        'pares': 'Pares',
        'impares': 'Ímpares',
        'primos': 'Primos',
        'fibonacci': 'Fibonacci',
        'acertos_ultimo': 'Acertos Último',
        'acertos_penultimo': 'Acertos Penúltimo',
        'historico_11': '11 Pontos',
        'historico_12': '12 Pontos',
        'historico_13': '13 Pontos',
        'historico_14': '14 Pontos',
        'historico_15': '15 Pontos'
    })
    
    print("\nPalpites Gerados:")
    print(tabulate(df, headers='keys', tablefmt='grid', showindex=True))

if __name__ == "__main__":
    simular_lotofacil()
