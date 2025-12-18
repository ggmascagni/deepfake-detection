# Guia de Contribuição

## 🤝 Como Contribuir

Agradecemos seu interesse em contribuir com este projeto de pesquisa acadêmica!

### Tipos de Contribuição

- **Bug reports**: Relatar problemas encontrados
- **Feature requests**: Sugestões de novas funcionalidades
- **Code improvements**: Melhorias de código e refatoração
- **Documentation**: Melhorias na documentação
- **Tests**: Adição de testes

---

## 🐛 Reportar Bugs

Use a seção de Issues do GitHub (ou envie um email para os autores).

**Inclua:**
1. Descrição clara do problema
2. Passos para reproduzir
3. Comportamento esperado vs atual
4. Versões de Python e dependências
5. Logs relevantes (de `deepfake_detection.log`)

**Exemplo:**
```
Título: Erro ao processar vídeo com resolução 4K

Descrição:
O script extract_features.py falha com vídeos em 4K.

Passos:
1. Coloquei um vídeo 4K em data/raw/real/
2. Executei: python experiments/extract_features.py --real data/raw/real ...
3. Recebi: MemoryError: Unable to allocate ...

Esperado: Processar sem erros
Atual: Crash com MemoryError

Ambiente:
- Python 3.10
- opencv-python==4.8.0.76
- RAM: 8GB
```

---

## 💡 Sugerir Melhorias

Abra uma Issue com:
1. Caso de uso claro
2. Benefício esperado
3. Implementação proposta (opcional)
4. Exemplos de uso

---

## 💻 Contribuir Código

### Setup de Desenvolvimento

```bash
# Clone o repositório
git clone https://github.com/user/deepfake-detection.git
cd deepfake-detection

# Crie um branch para sua feature
git checkout -b feature/sua-feature

# Configure ambiente
bash quickstart.sh  # ou quickstart.bat no Windows

# Faça suas mudanças
```

### Padrões de Código

**Python Style Guide:**
- Siga [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use nomes descritivos
- Máximo 100 caracteres por linha
- Docstrings em português (PT-BR)

**Exemplo:**
```python
def calculate_eye_aspect_ratio(eye_landmarks: np.ndarray) -> float:
    """
    Calcula o Eye Aspect Ratio para um olho.
    
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    
    Args:
        eye_landmarks: Array com 6 pontos do olho (6, 2)
    
    Returns:
        Valor de EAR
    
    Raises:
        ValueError: Se landmarks não tiver shape (6, 2)
    """
    if len(eye_landmarks) != 6:
        raise ValueError(f"Esperado 6 pontos, recebido {len(eye_landmarks)}")
    
    # Implementação...
    return ear
```

### Testes

Sempre adicione testes para novas funcionalidades:

```python
# tests/test_ear.py
import unittest
from src.ear import EyeAspectRatio

class TestEAR(unittest.TestCase):
    def setUp(self):
        self.ear = EyeAspectRatio()
    
    def test_valid_input(self):
        eye = np.random.rand(6, 2) * 100
        result = self.ear.calculate_eye_aspect_ratio(eye)
        self.assertIsInstance(result, float)
    
    def test_invalid_input(self):
        eye = np.random.rand(5, 2)  # Entrada inválida
        with self.assertRaises(ValueError):
            self.ear.calculate_eye_aspect_ratio(eye)
```

### Commits

**Mensagens de commit claras:**
```
[Feature] Adicionar análise de movimento de cabeça

- Implementa cálculo de movimento de cabeça usando nariz como referência
- Adiciona feature 'head_movement_mean' ao extrator
- Inclui testes unitários

Ref: #42
```

**Prefixos comuns:**
- `[Feature]` - Nova funcionalidade
- `[Fix]` - Correção de bug
- `[Refactor]` - Refatoração de código
- `[Docs]` - Documentação
- `[Test]` - Testes
- `[Performance]` - Otimização

### Pull Requests

1. Crie um PR com descrição clara
2. Referencie issues relacionadas (`Fixes #123`)
3. Descreva as mudanças principais
4. Inclua exemplos se aplicável

**Template:**
```markdown
## Descrição
Breve descrição das mudanças.

## Tipo de Mudança
- [ ] Bug fix
- [ ] Nova feature
- [ ] Breaking change
- [ ] Documentation update

## Como foi testado?
Descreva os testes realizados.

## Checklist
- [ ] Meu código segue o style guide (PEP 8)
- [ ] Realizei self-review do meu próprio código
- [ ] Adicionei comentários onde necessário
- [ ] Adicionei testes
- [ ] Atualizei documentação
- [ ] Não gerei novos warnings
```

---

## 📚 Documentação

Ao adicionar novas funcionalidades:

1. **Docstrings completas** em português
2. **Exemplos de uso** no código
3. **Atualizar README.md** se necessário
4. **Adicionar à seção apropriada**

**Exemplo de docstring:**
```python
def compute_jitter(landmarks_seq: List[np.ndarray]) -> Dict[str, float]:
    """
    Calcula métricas de variação temporal (jitter) dos landmarks.
    
    O jitter mede a instabilidade dos landmarks entre frames consecutivos.
    Valores altos indicam possível deepfake.
    
    Args:
        landmarks_seq: Lista de arrays de landmarks por frame
                      Cada elemento tem shape (468, 2)
    
    Returns:
        Dicionário contendo:
        - 'jitter_mean': Média do jitter (float)
        - 'jitter_std': Desvio padrão (float)
        - 'jitter_max': Valor máximo (float)
    
    Raises:
        ValueError: Se lista vazia ou frames inválidos
    
    Example:
        >>> landmarks = [np.random.rand(468, 2) for _ in range(30)]
        >>> metrics = compute_jitter(landmarks)
        >>> print(metrics['jitter_mean'])
    """
```

---

## 🧪 Testes

Para adicionar testes:

```bash
# Criar arquivo de teste
mkdir -p tests
touch tests/test_meu_modulo.py

# Executar testes
python -m pytest tests/
```

**Cobertura:**
```bash
pip install pytest pytest-cov
pytest --cov=src tests/
```

---

## 🚀 Deployment

Para preparar uma nova versão:

1. Atualizar versão em `src/__init__.py`
2. Atualizar `CHANGELOG.md`
3. Criar um tag git
4. Atualizar GitHub releases

```bash
git tag v1.1.0
git push origin v1.1.0
```

---

## 📖 Recursos Úteis

- [PEP 8 - Python Style Guide](https://www.python.org/dev/peps/pep-0008/)
- [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)
- [NumPy Docstring Guide](https://numpydoc.readthedocs.io/)
- [Semantic Commit Messages](https://www.conventionalcommits.org/)

---

## ❓ Dúvidas?

Contate os autores ou abra uma Issue com a tag `[Question]`.

---

## 📄 Código de Conduta

Este projeto adota um código de conduta aberto e inclusivo. Esperamos:
- Respeito por diferentes opiniões
- Críticas construtivas
- Foco na colaboração
- Inclusão de pessoas de diferentes backgrounds

Comportamentos inaceitáveis (assédio, discriminação, etc.) não serão tolerados.

---

## 🙏 Agradecimentos

Obrigado por contribuir! Cada contribuição faz este projeto melhor.

**Contribuidores serão creditados em:**
- GitHub Contributors
- README.md (seção de créditos)
- Documentação do projeto

---

**Última atualização:** Dezembro 2025
