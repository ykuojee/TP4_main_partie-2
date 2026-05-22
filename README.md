# TP4 Partie 2 — RAG Agentique

Système de RAG agentique basé sur LangGraph pour analyser un CV au format PDF.

## Structure

```
TP4_main_partie2/
├── CV.pdf                  # CV de Aymane Daouki
├── rag_agentic.ipynb       # Notebook principal (Run All pour exécuter)
├── app.py                  # Agent LangGraph (utilisé par langgraph.json)
├── main.py                 # Point d'entrée CLI
├── langgraph.json          # Configuration LangGraph Studio
├── pyproject.toml          # Dépendances du projet
└── .env                    # (à créer) contenant OPENAI_API_KEY=sk-...
```

## Démarrage rapide

1. **Créer le fichier `.env`** à la racine du projet :
   ```
   OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxx
   ```

2. **Installer les dépendances** (dans le notebook, la première cellule le fait automatiquement) :
   ```bash
   pip install faiss-cpu pypdf langchain langchain-community langchain-openai langgraph tiktoken python-dotenv
   ```

3. **Ouvrir `rag_agentic.ipynb`** dans Jupyter et cliquer sur **Run All**.

## Bugs corrigés

| Problème original | Correction |
|---|---|
| `from langchain.agents import create_agent` (n'existe pas) | `from langgraph.prebuilt import create_react_agent` |
| `from dotenv.ipython import load_dotenv` (module incorrect) | `from dotenv import load_dotenv` |
| `from langchain.messages import HumanMessage` (déprécié) | `from langchain_core.messages import HumanMessage` |
| `retriever(kwargs={"k": 10})` (mauvais paramètre) | `retriever(search_kwargs={"k": 4})` |
| `get_company_info` appelé avec le nom de la candidate | System prompt corrigé + base de données d'entreprises ajoutée |
