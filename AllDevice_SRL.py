# ============================================================
# ALLDEVICE_SRL.py
# FLASK-COMPATIBLE VERSION
# ============================================================

import asyncio
import aiohttp
import aiofiles
import platform
import ssl
import re

from pathlib import Path

import pandas as pd

from bs4 import BeautifulSoup
from urllib.parse import urljoin

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

import torch
import certifi

# ============================================================
# PLATFORM DETECTION
# ============================================================

SYSTEM_NAME = platform.system()

IS_WINDOWS = SYSTEM_NAME == "Windows"
IS_MAC = SYSTEM_NAME == "Darwin"
IS_LINUX = SYSTEM_NAME == "Linux"

# ============================================================
# WINDOWS EVENT LOOP FIX
# ============================================================

if IS_WINDOWS:

    asyncio.set_event_loop_policy(
        asyncio.WindowsSelectorEventLoopPolicy()
    )

# ============================================================
# DEVICE DETECTION
# ============================================================

if torch.backends.mps.is_available():

    DEVICE = "mps"

elif torch.cuda.is_available():

    DEVICE = "cuda"

else:

    DEVICE = "cpu"

print(f"\nUsing device: {DEVICE}")

# ============================================================
# CONFIG
# ============================================================

HEADERS = {
    "User-Agent": "Mozilla/5.0"
}

CORE_API_KEY = "YOUR_CORE_API_KEY"

SIMILARITY_THRESHOLD = 0.25

MAX_PAGES = 200

OPENALEX_PER_PAGE = 50

MAX_CONCURRENT_REQUESTS = 5

# ============================================================
# SSL
# ============================================================

ssl_context = ssl.create_default_context(
    cafile=certifi.where()
)

print("\nUsing certifi SSL certificates")

# ============================================================
# MODEL LOAD ONCE
# ============================================================

print("\nLoading AI Model...")

model = SentenceTransformer(
    "all-MiniLM-L6-v2",
    device=DEVICE
)

print("AI Model Loaded")

# ============================================================
# ABBREVIATIONS
# ============================================================

ABBREVIATIONS = {

    "AI": "artificial intelligence",

    "ML": "machine learning",

    "DL": "deep learning",

    "NLP": "natural language processing",

    "CV": "computer vision",

    "RL": "reinforcement learning"
}

# ============================================================
# SAFE GET
# ============================================================

def safe_get(dictionary, keys, default=""):

    current = dictionary

    for key in keys:

        if not isinstance(current, dict):

            return default

        current = current.get(key)

        if current is None:

            return default

    return current

# ============================================================
# CLEAN FILENAME
# ============================================================

def clean_filename(name):

    return re.sub(
        r'[\\/*?:"<>|]',
        "",
        name
    )

# ============================================================
# QUERY NORMALIZATION
# ============================================================

def normalize_query(topic):

    query = topic.replace("-", " ")

    words = query.split()

    expanded_words = []

    for word in words:

        upper_word = word.upper()

        if upper_word in ABBREVIATIONS:

            expanded_words.extend(

                ABBREVIATIONS[
                    upper_word
                ].split()
            )

        else:

            expanded_words.append(word)

    return " ".join(expanded_words)

# ============================================================
# KEYWORD EXTRACTION
# ============================================================

def extract_keywords(query):

    words = re.findall(
        r'\b\w+\b',
        query.lower()
    )

    return [

        word

        for word in words

        if word not in ENGLISH_STOP_WORDS
    ]

# ============================================================
# QUERY GENERATOR
# ============================================================

def generate_search_queries(topic):

    normalized = normalize_query(topic)

    keywords = extract_keywords(normalized)

    queries = []

    queries.append(normalized)

    queries.append(
        " ".join(keywords)
    )

    queries = list(
        dict.fromkeys(queries)
    )

    return queries

# ============================================================
# PDF CHECK
# ============================================================

def is_pdf_content_type(content_type):

    if not content_type:

        return False

    return (
        "application/pdf"
        in content_type.lower()
    )

# ============================================================
# FIND PDF LINK
# ============================================================

async def find_pdf_link(
    session,
    page_url
):

    try:

        async with session.get(
            page_url,
            timeout=30
        ) as response:

            html = await response.text()

        soup = BeautifulSoup(
            html,
            "html.parser"
        )

        for link in soup.find_all(
            "a",
            href=True
        ):

            href = link["href"]

            if ".pdf" in href.lower():

                return urljoin(
                    page_url,
                    href
                )

    except:

        return None

    return None

# ============================================================
# OPENALEX PDF
# ============================================================

async def get_openalex_pdf(
    session,
    paper
):

    oa_url = safe_get(
        paper,
        ["open_access", "oa_url"],
        ""
    )

    if not oa_url:

        return None

    try:

        async with session.get(
            oa_url,
            timeout=30,
            allow_redirects=True
        ) as response:

            content_type = response.headers.get(
                "Content-Type",
                ""
            )

            if is_pdf_content_type(
                content_type
            ):

                return str(response.url)

            final_url = str(response.url)

        return await find_pdf_link(
            session,
            final_url
        )

    except:

        return None

# ============================================================
# SEMANTIC SCHOLAR
# ============================================================

async def search_semantic_scholar_pdf(
    session,
    title
):

    try:

        url = (
            "https://api.semanticscholar.org/"
            "graph/v1/paper/search"
        )

        params = {

            "query": title,

            "limit": 3,

            "fields": "openAccessPdf"
        }

        async with session.get(
            url,
            params=params,
            timeout=30
        ) as response:

            data = await response.json()

        papers = data.get(
            "data",
            []
        )

        for paper in papers:

            pdf_data = paper.get(
                "openAccessPdf"
            )

            if pdf_data:

                pdf_url = pdf_data.get(
                    "url"
                )

                if pdf_url:

                    return pdf_url

    except:

        return None

    return None

# ============================================================
# DOWNLOAD PDF
# ============================================================

async def download_pdf(
    session,
    pdf_url,
    pdf_path
):

    try:

        async with session.get(
            pdf_url,
            timeout=60
        ) as response:

            content_type = response.headers.get(
                "Content-Type",
                ""
            )

            if not is_pdf_content_type(
                content_type
            ):

                return False

            async with aiofiles.open(
                pdf_path,
                "wb"
            ) as f:

                async for chunk in response.content.iter_chunked(1024):

                    await f.write(chunk)

        return True

    except:

        return False

# ============================================================
# PROCESS PAPER
# ============================================================

async def process_paper(
    semaphore,
    session,
    paper,
    state
):

    async with semaphore:

        try:

            # HARD LIMIT
            if state["downloaded_pdfs"] >= state["TARGET_PDFS"]:

                return None

            title = paper.get(
                "title",
                ""
            )

            doi = paper.get(
                "doi",
                ""
            )

            year = paper.get(
                "publication_year",
                0
            )

            if year < state["YEAR_FROM"]:

                return None

            if doi in state["downloaded_dois"]:

                return None

            abstract = ""

            abstract_inverted = paper.get(
                "abstract_inverted_index"
            )

            if abstract_inverted:

                positions = {}

                for word, pos_list in abstract_inverted.items():

                    for pos in pos_list:

                        positions[pos] = word

                ordered = [

                    positions[i]

                    for i in sorted(positions)
                ]

                abstract = " ".join(
                    ordered
                )

            if not abstract:

                return None

            abstract_embedding = model.encode(
                [abstract]
            )

            similarity = cosine_similarity(
                state["topic_embedding"],
                abstract_embedding
            )[0][0]

            if similarity < SIMILARITY_THRESHOLD:

                return None

            print(f"\nSearching PDF:")
            print(title)

            pdf_url = await get_openalex_pdf(
                session,
                paper
            )

            if not pdf_url:

                pdf_url = await search_semantic_scholar_pdf(
                    session,
                    title
                )

            if not pdf_url:

                return None

            safe_title = clean_filename(
                title
            )

            pdf_path = (
                state["pdf_folder"]
                / f"{safe_title}.pdf"
            )

            success = await download_pdf(
                session,
                pdf_url,
                pdf_path
            )

            if not success:

                return None

            # THREAD SAFE LOCK
            async with state["download_lock"]:

                if state["downloaded_pdfs"] >= state["TARGET_PDFS"]:

                    return None

                state["downloaded_dois"].add(doi)

                state["downloaded_pdfs"] += 1

                print(
                    f"Downloaded:"
                    f" {state['downloaded_pdfs']}/"
                    f"{state['TARGET_PDFS']}"
                )

            authors = []

            for author in paper.get(
                "authorships",
                []
            ):

                name = safe_get(
                    author,
                    ["author", "display_name"],
                    ""
                )

                if name:

                    authors.append(name)

            authors_str = ", ".join(authors)

            journal = safe_get(
                paper,
                [
                    "primary_location",
                    "source",
                    "display_name"
                ],
                ""
            )

            citations = paper.get(
                "cited_by_count",
                0
            )

            record = {

                "Title": title,

                "Abstract": abstract,

                "Authors": authors_str,

                "Journal": journal,

                "Year": year,

                "DOI": doi,

                "Citations": citations,

                "SimilarityScore": similarity,

                "PDF_Path": str(pdf_path)
            }

            return record

        except Exception as e:

            print(e)

            return None

# ============================================================
# MAIN
# ============================================================

async def main(state):

    semaphore = asyncio.Semaphore(
        MAX_CONCURRENT_REQUESTS
    )

    connector = aiohttp.TCPConnector(

        limit=MAX_CONCURRENT_REQUESTS,

        ssl=ssl_context
    )

    async with aiohttp.ClientSession(

        headers=HEADERS,

        connector=connector

    ) as session:

        page = 1

        while (

            state["downloaded_pdfs"]
            <
            state["TARGET_PDFS"]

            and

            page <= MAX_PAGES
        ):

            current_query = state["SEARCH_QUERIES"][
                (page - 1)
                %
                len(state["SEARCH_QUERIES"])
            ]

            print(f"\nPAGE {page}")
            print(f"QUERY: {current_query}")

            url = (
                "https://api.openalex.org/works"
            )

            params = {

                "search": current_query,

                "page": page,

                "per-page": OPENALEX_PER_PAGE
            }

            try:

                async with session.get(
                    url,
                    params=params,
                    timeout=30
                ) as response:

                    data = await response.json()

                papers = data.get(
                    "results",
                    []
                )

            except Exception as e:

                print(e)

                break

            if not papers:

                break

            tasks = []

            for paper in papers:

                if state["downloaded_pdfs"] >= state["TARGET_PDFS"]:

                    break

                tasks.append(

                    process_paper(
                        semaphore,
                        session,
                        paper,
                        state
                    )
                )

            results = await asyncio.gather(
                *tasks
            )

            for record in results:

                if record:

                    state["records"].append(record)

            page += 1

    df = pd.DataFrame(
        state["records"]
    )

    if df.empty:

        return {

            "status": "failed",

            "downloaded_pdfs": 0,

            "folder": str(state["folder_name"])
        }

    # ============================================================
    # CLUSTERING
    # ============================================================

    embeddings = model.encode(
        df["Abstract"].tolist()
    )

    num_clusters = min(
        5,
        len(df)
    )

    if num_clusters > 1:

        kmeans = MiniBatchKMeans(

            n_clusters=num_clusters,

            random_state=42
        )

        clusters = kmeans.fit_predict(
            embeddings
        )

        df["ThemeCluster"] = clusters

    else:

        df["ThemeCluster"] = 0

    # ============================================================
    # SAVE METADATA
    # ============================================================

    metadata_path = (
        state["folder_name"]
        / "metadata.csv"
    )

    df.to_csv(
        metadata_path,
        index=False
    )

    return {

        "status": "completed",

        "downloaded_pdfs":
        state["downloaded_pdfs"],

        "folder":
        str(state["folder_name"])
    }

# ============================================================
# START PIPELINE
# ============================================================

def start_pipeline(
    topic,
    target_pdfs,
    year_from
):

    SEARCH_QUERIES = generate_search_queries(
        topic
    )

    downloads_dir = (
        Path.home()
        / "Downloads"
    )

    folder_name = downloads_dir / clean_filename(
        topic
    )

    folder_name.mkdir(
        exist_ok=True
    )

    pdf_folder = folder_name / "pdfs"

    pdf_folder.mkdir(
        exist_ok=True
    )

    topic_embedding = model.encode(
        [topic]
    )

    state = {

        "TOPIC": topic,

        "TARGET_PDFS":
        int(target_pdfs),

        "YEAR_FROM":
        int(year_from),

        "SEARCH_QUERIES":
        SEARCH_QUERIES,

        "folder_name":
        folder_name,

        "pdf_folder":
        pdf_folder,

        "topic_embedding":
        topic_embedding,

        "records": [],

        "downloaded_dois":
        set(),

        "downloaded_pdfs":
        0,

        "download_lock":
        asyncio.Lock()
    }

    result = asyncio.run(
        main(state)
    )

    return result