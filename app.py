from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import tiktoken

load_dotenv(override=True)

# --- Chargement et indexation du CV ---
loader = PyPDFLoader("CV.pdf")
tokenizer = tiktoken.encoding_for_model("gpt-4o-mini")

splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name=tokenizer.name,
    chunk_size=300,
    chunk_overlap=20
)

chunks = loader.load_and_split(splitter)
embeddings_model = OpenAIEmbeddings()

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings_model
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# --- Outils ---
@tool
def retriever_tool(query: str) -> str:
    """Recherche des informations sur la candidate Niema Nassime dans son CV :
    - Nom, prénom, diplômes
    - Expérience professionnelle (ex: OCP Group)
    - Compétences techniques (Python, ML, Deep Learning, LangChain, RAG...)
    - Projets académiques
    - Informations de contact
    """
    relevant_chunks = retriever.invoke(query)
    context_list = [d.page_content for d in relevant_chunks]
    context = "\n".join(context_list)
    return context


@tool
def get_company_info(company_name: str) -> dict:
    """Consulte les informations sur une entreprise donnée par son nom.

    Args:
        company_name: Le nom de l'entreprise à rechercher (ex: 'OCP', 'EMSI').

    Returns:
        Un dictionnaire avec le nom, le domaine, le siège et le chiffre d'affaires.
    """
    companies_db = {
        "ocp": {
            "company_name": "OCP Group",
            "domaine": "Mines & Phosphates",
            "turnover": 9_800_000_000,
            "siege": "Casablanca, Maroc",
            "effectif": "20 000+ employés"
        },
        "emsi": {
            "company_name": "EMSI — École Marocaine des Sciences de l'Ingénieur",
            "domaine": "Enseignement supérieur & Formation",
            "turnover": None,
            "siege": "Casablanca, Maroc",
            "effectif": "N/A (établissement d'enseignement)"
        }
    }
    key = company_name.lower().strip()
    for k, v in companies_db.items():
        if k in key or key in k:
            return v
    return {
        "company_name": company_name,
        "domaine": "IT",
        "turnover": 120_870_000,
        "siege": "Maroc",
        "effectif": "N/A"
    }


# --- Agent ---
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

my_agent = create_react_agent(
    model=llm,
    tools=[retriever_tool, get_company_info],
    prompt=(
        "Tu es un assistant RH expert. Réponds aux questions de l'utilisateur en utilisant les outils fournis.\n"
        "- Utilise retriever_tool pour toute question sur la candidate (nom, prénom, diplômes, compétences, expérience, projets).\n"
        "- Utilise get_company_info uniquement quand on te demande des infos sur une entreprise spécifique (ex: OCP, EMSI).\n"
        "- Ne confonds jamais le nom de la candidate avec un nom d'entreprise."
    )
)
