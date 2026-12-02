# Jims Candidate MCP server
# v2.8 - lighter searches (5 profiles each) and results spread across states; v2.7 added energy years and Texas
from fastmcp import FastMCP
from apify_client import ApifyClient, ApifyClientAsync
from dotenv import load_dotenv
from ddgs import DDGS
from tavily import AsyncTavilyClient
from rank_bm25 import BM25Okapi
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from collections import Counter
from functools import cache
from datetime import date
import numpy as np
import httpx
import trafilatura
import os
import re
import sys
import asyncio 
import requests


load_dotenv()
apifyKey = os.getenv("APIFY_API_KEY")
tavilyKey = os.getenv("TAVILY_API_KEY")
hunterKey = os.getenv("HUNTERIO_API_KEY")

mcp = FastMCP("Candidate Research")

searchEngines = ["yahoo", "yandex", "bing", "wikipedia"]
resultsPerEngine = 10
pagesToFetch = 8
maxChunksPerPage = 15
maxResultsPerPage = 2
rrfK = 60
rerankCandidates = 30
fetchTimeout = 10
fetchHeaders = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"}

#Each job title is searched in each location by two actors at once, and the results are merged
#Cost (free plan): memo23 $0.005 per run + $0.006 per full profile, API Maestro $0.005 per profile
#So one title in one location with 5 profiles from each actor is about $0.06 at most
#2 titles in 5 states is 10 searches, about $0.60, and Eloka's 4 role run is about $2.40 at most
#Each name in exclude_names adds one profile per run, up to maxProfilesPerSearch
memo23Actor = "memo23/linkedin-people-search"
maestroActor = "apimaestro/linkedin-profile-search-scraper"
profilesPerSearch = 5
maxProfilesPerSearch = 15 #cap so a long seen list can't run up the actor bill
maxSearchRuns = 10 #cap on titles x locations per call, about $0.60 at most
maxConcurrentRuns = 5 #free plan concurrent run limit
candidatesToReturn = 5
minGapMonths = 3
experienceBuckets = {"1": (0, 1), "2": (1, 2), "3": (3, 5), "4": (6, 10), "5": (10, 60)} #actor yearsOfExperienceIds
smallMidHeadcounts = ["B", "C", "D", "E", "F"] #1 to 1,000 employees
territoryStates = ["Maryland", "Delaware", "New Jersey", "Pennsylvania", "New York", "Connecticut", "Massachusetts", "Rhode Island", "Texas"]
energyKeywords = [
    "energy procurement", "energy broker", "energy brokerage", "retail energy", "electricity supply",
    "natural gas supply", "electric and gas", "power and gas", "deregulated", "commercial energy",
    "energy consultant", "energy advisor", "constellation", "nrg", "direct energy", "engie",
    "freepoint", "smartestenergy", "smartest energy", "calpine", "agera", "spark energy",
]
monthNumbers = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4, "May": 5, "Jun": 6, "Jul": 7, "Aug": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
monthNames = list(monthNumbers.keys())

textSplitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

linkedinResearch_description = """
Searches LinkedIn, and returns candidate information

Args:
first_name: str,
last_name: str,
schools: list[str] | None = []
locations: list[str] | None = []

Return:
dict

"""

megaSearch_description = """
Searches Tavily, Yahoo, Yandex, Bing and Wikipedia, reads the top pages, and returns the most relevant passages ranked with hybrid search (BM25 + embeddings) and a cross encoder reranker

Args:
- search_query: str (what to search for e.g "Jane Doe Sunlight Energy Group")
- top_k: int (how many passages to return, default 5)

Returns:
- list of Documents with page_content (page title + passage) and metadata (url, engine, title, rerank_score)
"""

findSalesCandidates_description = """
Recruiting tool: finds salespeople on LinkedIn in SEG's territory and hiring states (MD, DE, NJ, PA, NY, CT, MA, RI, TX) by current job title and years of experience. Each job title is searched separately in each location, by two LinkedIn scrapers whose results are merged. Leaves out anyone outside the requested locations or experience range, with large employment gaps, who changes jobs too often, or who was already seen, and checks each person's full work history for energy procurement. Returns up to 5 candidates, spread across the requested states, energy matches first.

Args:
- job_titles: list[str] (current job titles to search, each one is its own search e.g ["Account Executive", "Energy Advisor", "Energy Consultant"]; energy reps are rarely titled "Account Executive", so add energy titles that fit the role)
- locations: list[str] | None (states or cities inside SEG's territory e.g ["Maryland", "Baltimore"], default is the whole territory; job titles x locations can be at most 10, so name states when searching several titles)
- min_years: int (minimum years of experience, default 0)
- max_years: int (maximum years of experience, default 40)
- require_energy: bool (only return people whose work history matched energy procurement, default False)
- small_mid_companies_only: bool (asks one of the two scrapers for people whose current company has 1,000 employees or fewer; the other can't filter by company size, default True)
- max_gap_months: int (leave out anyone with an employment gap longer than this many months, default 6)
- min_average_tenure_months: int (leave out anyone whose average time per company is shorter than this many months, default 12)
- exclude_names: list[str] | None (names already seen, e.g. every line of people.txt; these people are skipped before the top 5 are picked)

Returns:
- list of up to 5 dicts with name, headline, current_role, location, linkedin_url, open_to_work, years_experience, energy_years_experience (years only in jobs that matched energy, shown for information and never used to filter), companies, average_tenure_months, longest_gap_months, gaps (each gap has from, to and months) and energy_evidence (each matched job as "title at company (matched 'keyword')", flagged when the job mentions solar)
"""

findEmail_description = """
Recruiting tool: finds a candidate's work email with Hunter.io from their name and company

Args:
- first_name: str
- last_name: str
- company_domain: str | None (company website domain e.g "sunlightenergygroup.com", most accurate)
- company: str | None (company name when the domain is unknown e.g "Sunlight Energy Group")

Returns:
- dict with email, score (confidence 0-100), position, company, domain, verification and sources, or an error
""" 

instantSearchDescription = """  
# Search engine that provides instant results however the search query must be basic as it is good for Entity summaries 

# Args: 
# - search_query: str 

# Returns: 
# - list[str] (information returned)
# """
@mcp.tool(description=instantSearchDescription, tags={"research"})
def useInstantSearch(search_query: str) -> tuple[str] | str: 
    try:   
        url = f"https://api.duckduckgo.com/?q={search_query}&format=json"
        response = requests.get(url) 
        data = response.json() 
        abstract_info = data.get("Abstract", "NOTHING FOUND") 
        source = data.get("AbstractSource", "NOTHING FOUND") 
        return (abstract_info, source) 
    except: 
        return "Tool did not work"
    

@mcp.tool(description=linkedinResearch_description, tags={"research"})
async def linkedInSearch(first_name: str, last_name: str, schools: list[str] | None = [], locations: list[str] | None = []) -> list[dict]:
    client = ApifyClient(token=apifyKey)
    candidate_info = []
    run_input = {
        "profileScraperMode": "Full",
        "firstName": first_name,
        "lastName": last_name,
        "strictSearch": True,
        "maxPages": 1,
        "maxItems": 5,
        "schools": schools,
        "locations": locations
    }
    run = client.actor("CP1SVZfEwWflrmWCX").call(run_input=run_input)
    for item in client.dataset(run["defaultDatasetId"]).iterate_items():
        candidate_info.append(item)
    return candidate_info


# loaded on first megaSearch call so the server starts fast
@cache
def getEmbeddingsModel() -> TextEmbedding:
    return TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")


@cache
def getRerankerModel() -> TextCrossEncoder:
    return TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")


def embedTexts(texts: list[str]) -> np.ndarray:
    embeddings = np.array(list(getEmbeddingsModel().embed(texts)))
    return embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)


async def searchTavily(query: str) -> list[Document]:
    try:
        tavilyClient = AsyncTavilyClient(api_key=tavilyKey)
        response = await tavilyClient.search(query, max_results=resultsPerEngine, include_raw_content="text")
    except Exception as e:
        print(f"tavily search failed: {e}", file=sys.stderr)
        return []
    documents = []
    for result in response["results"]:
        pageContent = f"{result['title']}\n{result['content']}"
        metadata = {"url": result["url"], "engine": "tavily", "page_text": result.get("raw_content") or ""}
        documents.append(Document(page_content=pageContent, metadata=metadata))
    return documents


def searchEngine(query: str, engine: str) -> list[Document]:
    try:
        engineResults = DDGS().text(query, backend=engine, max_results=resultsPerEngine)
    except Exception as e:
        print(f"{engine} search failed: {e}", file=sys.stderr)
        return []
    documents = []
    for result in engineResults:
        pageContent = f"{result.get('title', '')}\n{result.get('body', '')}"
        metadata = {"url": result.get("href", ""), "engine": engine, "page_text": ""}
        documents.append(Document(page_content=pageContent, metadata=metadata))
    return documents


def removeDuplicates(documents: list[Document]) -> list[Document]:
    seenUrls = set()
    uniqueDocuments = []
    for document in documents:
        url = document.metadata["url"]
        if url in seenUrls:
            continue
        seenUrls.add(url)
        uniqueDocuments.append(document)
    return uniqueDocuments


async def searchAllEngines(query: str) -> list[Document]:
    # tavily goes first so its copy of a duplicate url, which has the page text, is the one kept
    engineSearches = [searchTavily(query)]
    for engine in searchEngines:
        engineSearches.append(asyncio.to_thread(searchEngine, query, engine))
    engineResults = await asyncio.gather(*engineSearches)
    documents = []
    for results in engineResults:
        documents.extend(results)
    return removeDuplicates(documents)


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rankPositions(scores: list[float]) -> list[int]:
    sortedIndexes = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
    positions = [0] * len(scores)
    for rank, index in enumerate(sortedIndexes):
        positions[index] = rank
    return positions


def hybridSearch(query: str, documents: list[Document]) -> list[Document]:
    """
    Scores every document two ways, BM25 for exact keyword matches (names, companies)
    and embedding similarity for meaning, then merges the two rankings with
    reciprocal rank fusion so neither score scale dominates the other.
    """
    texts = [document.page_content for document in documents]

    bm25 = BM25Okapi([tokenize(text) for text in texts])
    bm25Scores = bm25.get_scores(tokenize(query)).tolist()

    queryEmbedding = embedTexts([query])[0]
    documentEmbeddings = embedTexts(texts)
    denseScores = (documentEmbeddings @ queryEmbedding).tolist()

    bm25Ranks = rankPositions(bm25Scores)
    denseRanks = rankPositions(denseScores)
    fusedScores = []
    for bm25Rank, denseRank in zip(bm25Ranks, denseRanks):
        fusedScores.append(1 / (rrfK + bm25Rank + 1) + 1 / (rrfK + denseRank + 1))

    rankedIndexes = sorted(range(len(documents)), key=lambda index: fusedScores[index], reverse=True)
    return [documents[index] for index in rankedIndexes]


async def fetchPageText(httpClient: httpx.AsyncClient, url: str) -> str:
    try:
        response = await httpClient.get(url)
        if response.status_code != 200 or "html" not in response.headers.get("content-type", ""):
            return ""
        pageText = await asyncio.to_thread(trafilatura.extract, response.text)
        return pageText or ""
    except Exception as e:
        print(f"fetch failed for {url}: {e}", file=sys.stderr)
        return ""


async def fetchMissingPages(documents: list[Document]) -> list[Document]:
    missingPages = [document for document in documents if not document.metadata["page_text"]]
    async with httpx.AsyncClient(timeout=fetchTimeout, follow_redirects=True, headers=fetchHeaders) as httpClient:
        pageTexts = await asyncio.gather(*[fetchPageText(httpClient, document.metadata["url"]) for document in missingPages])
    for document, pageText in zip(missingPages, pageTexts):
        document.metadata["page_text"] = pageText
    return documents


def chunkPages(documents: list[Document]) -> list[Document]:
    """
    Splits each page into passages with the page title on top so the rankers know
    where a passage came from. Pages that could not be read (blocked, PDF, timeout)
    fall back to their search snippet so they still get ranked.
    """
    chunks = []
    for document in documents:
        title = document.page_content.split("\n")[0]
        metadata = {"url": document.metadata["url"], "engine": document.metadata["engine"], "title": title}
        pageText = document.metadata["page_text"]
        if not pageText:
            chunks.append(Document(page_content=document.page_content, metadata=metadata))
            continue
        splittedText = textSplitter.split_text(pageText)[:maxChunksPerPage]
        for chunk in splittedText:
            chunks.append(Document(page_content=f"{title}\n{chunk}", metadata=metadata.copy()))
    return chunks


def rerankDocuments(query: str, documents: list[Document]) -> list[Document]:
    texts = [document.page_content for document in documents]
    rerankScores = list(getRerankerModel().rerank(query, texts))
    for document, score in zip(documents, rerankScores):
        document.metadata["rerank_score"] = round(float(score), 4)
    return sorted(documents, key=lambda document: document.metadata["rerank_score"], reverse=True)


def pickTopResults(documents: list[Document], top_k: int) -> list[Document]:
    # caps passages per page so one long page can't fill every slot
    pageCounts = Counter()
    topResults = []
    for document in documents:
        url = document.metadata["url"]
        if pageCounts[url] >= maxResultsPerPage:
            continue
        pageCounts[url] += 1
        topResults.append(document)
        if len(topResults) == top_k:
            break
    return topResults


@mcp.tool(description=megaSearch_description, tags={"research"})
async def megaSearch(search_query: str, top_k: int = 5) -> list[Document]:
    try:
        documents = await searchAllEngines(search_query)
        if not documents:
            return []
        rankedSnippets = await asyncio.to_thread(hybridSearch, search_query, documents)
        topPages = await fetchMissingPages(rankedSnippets[:pagesToFetch])
        chunks = chunkPages(topPages)
        rankedChunks = await asyncio.to_thread(hybridSearch, search_query, chunks)
        rerankedChunks = await asyncio.to_thread(rerankDocuments, search_query, rankedChunks[:rerankCandidates])
        return pickTopResults(rerankedChunks, top_k)
    except Exception as e:
        return [Document(page_content=f"Error occurred: {e}", metadata={})] 




@mcp.tool(description=findEmail_description, tags={"recruiting"})
async def findEmail(first_name: str, last_name: str, company_domain: str | None = None, company: str | None = None) -> dict:
    if not company_domain and not company:
        return {"error": "Provide company_domain or company"}
    params = {"first_name": first_name, "last_name": last_name, "api_key": hunterKey}
    if company_domain:
        params["domain"] = company_domain
    else:
        params["company"] = company
    try:
        async with httpx.AsyncClient(timeout=20) as httpClient:
            response = await httpClient.get("https://api.hunter.io/v2/email-finder", params=params)
        responseJson = response.json()
        if response.status_code != 200:
            return {"error": responseJson["errors"][0]["details"]}
        emailData = responseJson["data"]
        if not emailData["email"]:
            return {"error": f"No email found for {first_name} {last_name} at {emailData['domain'] or company}"}
        sources = [source["uri"] for source in emailData["sources"]]
        verification = emailData["verification"] or {}
        return {
            "email": emailData["email"],
            "score": emailData["score"],
            "position": emailData["position"],
            "company": emailData["company"],
            "domain": emailData["domain"],
            "verification": verification.get("status"),
            "sources": sources
        }
    except Exception as e:
        return {"error": f"Error occurred: {e}"}


def toMonthIndex(jobDate: dict | None, isEnd: bool) -> int | None:
    if not jobDate:
        return None
    if jobDate.get("text") == "Present":
        today = date.today()
        return today.year * 12 + today.month
    if not jobDate.get("year"):
        return None
    # year only dates count as the whole year
    defaultMonth = 12 if isEnd else 1
    month = monthNumbers.get(jobDate.get("month"), defaultMonth)
    return jobDate["year"] * 12 + month


def monthIndexToText(monthIndex: int) -> str:
    year = (monthIndex - 1) // 12
    month = (monthIndex - 1) % 12
    return f"{monthNames[month]} {year}"


def getJobPeriod(job: dict) -> list[int] | None:
    start = toMonthIndex(job.get("startDate"), isEnd=False)
    end = toMonthIndex(job.get("endDate"), isEnd=True)
    if start and end and end >= start:
        return [start, end]
    return None


def mergePeriods(periods: list[list[int]]) -> list[list[int]]:
    mergedPeriods = []
    for period in sorted(periods):
        if mergedPeriods and period[0] <= mergedPeriods[-1][1] + 1:
            mergedPeriods[-1][1] = max(mergedPeriods[-1][1], period[1])
        else:
            mergedPeriods.append(list(period))
    return mergedPeriods


def getEmploymentPeriods(profile: dict) -> list[list[int]]:
    """
    Turns the experience section into month ranges and merges overlapping jobs,
    so two jobs held at the same time don't hide or fake a gap.
    """
    periods = []
    for job in profile.get("experience") or []:
        period = getJobPeriod(job)
        if period:
            periods.append(period)
    return mergePeriods(periods)


def getCompanyTenures(profile: dict) -> list[int]:
    """
    Months spent at each company. Roles at the same company are combined so a
    promotion isn't counted as a job change, and internships are skipped since
    they are short by design.
    """
    companyPeriods = {}
    for job in profile.get("experience") or []:
        if "intern" in (job.get("employmentType") or "").lower():
            continue
        period = getJobPeriod(job)
        if period:
            companyPeriods.setdefault(job.get("companyName"), []).append(period)
    tenures = []
    for periods in companyPeriods.values():
        tenures.append(sum(end - start + 1 for start, end in mergePeriods(periods)))
    return tenures


def findGaps(periods: list[list[int]]) -> list[dict]:
    today = date.today()
    currentMonth = today.year * 12 + today.month
    gaps = []
    for previousPeriod, nextPeriod in zip(periods, periods[1:]):
        gapMonths = nextPeriod[0] - previousPeriod[1] - 1
        if gapMonths >= minGapMonths:
            gaps.append({"from": monthIndexToText(previousPeriod[1]), "to": monthIndexToText(nextPeriod[0]), "months": gapMonths})
    if periods and currentMonth - periods[-1][1] - 1 >= minGapMonths:
        gaps.append({"from": monthIndexToText(periods[-1][1]), "to": "Present", "months": currentMonth - periods[-1][1] - 1})
    return gaps


def getCurrentRole(profile: dict) -> str:
    for job in profile.get("experience") or []:
        endDate = job.get("endDate") or {}
        if endDate.get("text") == "Present":
            return f"{job.get('position')} at {job.get('companyName')}"
    return "No current role listed"


def getJobText(job: dict) -> str:
    return f"{job.get('position')} {job.get('companyName')} {job.get('description')}".lower()


def findEnergyKeyword(job: dict) -> str | None:
    jobText = getJobText(job)
    for keyword in energyKeywords:
        if keyword in jobText:
            return keyword
    return None


def findEnergyEvidence(profile: dict) -> list[str]:
    """
    Checks every job in the work history, not just the current one, for energy
    procurement terms and supplier names. Solar sales reps are often titled
    "Energy Consultant", so any match that mentions solar is flagged for Eloka.
    """
    energyEvidence = []
    for job in profile.get("experience") or []:
        keyword = findEnergyKeyword(job)
        if not keyword:
            continue
        evidence = f"{job.get('position')} at {job.get('companyName')} (matched '{keyword}')"
        if "solar" in getJobText(job):
            evidence += " - mentions solar"
        energyEvidence.append(evidence)
    return energyEvidence


def getEnergyYears(profile: dict) -> float:
    """
    Years spent only in jobs that matched energy terms, with overlapping energy
    jobs merged the same way as total experience. Shown to Eloka, never used to
    filter, so it can't shrink the search.
    """
    energyPeriods = []
    for job in profile.get("experience") or []:
        if not findEnergyKeyword(job):
            continue
        period = getJobPeriod(job)
        if period:
            energyPeriods.append(period)
    monthsInEnergy = sum(end - start + 1 for start, end in mergePeriods(energyPeriods))
    return round(monthsInEnergy / 12, 1)


def summarizeCandidate(profile: dict) -> dict:
    periods = getEmploymentPeriods(profile)
    gaps = findGaps(periods)
    monthsWorked = sum(end - start + 1 for start, end in periods)
    longestGap = max([gap["months"] for gap in gaps], default=0)
    tenures = getCompanyTenures(profile)
    averageTenure = round(sum(tenures) / len(tenures)) if tenures else 0
    location = profile.get("location") or {}
    parsedLocation = location.get("parsed") or {}
    return {
        "name": f"{profile.get('firstName', '')} {profile.get('lastName', '')}".strip(),
        "headline": profile.get("headline"),
        "current_role": getCurrentRole(profile),
        "location": location.get("linkedinText"),
        "linkedin_url": profile.get("linkedinUrl"),
        "open_to_work": profile.get("openToWork"),
        "country_code": location.get("countryCode"),
        "state": parsedLocation.get("state"),
        "years_experience": round(monthsWorked / 12, 1),
        "energy_years_experience": getEnergyYears(profile),
        "companies": len(tenures),
        "average_tenure_months": averageTenure,
        "longest_gap_months": longestGap,
        "gaps": gaps,
        "energy_evidence": findEnergyEvidence(profile)
    }


def normalizeName(name: str) -> str:
    # "Evan A.  Sooby" and "evan a. sooby" count as the same person
    return " ".join(name.lower().split())


def isInTerritory(candidate: dict) -> bool:
    if candidate["country_code"] != "US":
        return False
    # metro areas like "Washington DC-Baltimore Area" come back with no state, so they are kept
    if candidate["state"] and candidate["state"] not in territoryStates:
        return False
    return True


def isInRequestedLocations(candidate: dict, locations: list[str] | None) -> bool:
    # cities and metro areas can't be checked against a state, so only state searches are narrowed
    requestedStates = [location for location in locations or [] if location in territoryStates]
    if not requestedStates or not candidate["state"]:
        return True
    return candidate["state"] in requestedStates


def isGoodCandidate(candidate: dict, locations: list[str] | None, max_gap_months: int, min_average_tenure_months: int, min_years: int, max_years: int, require_energy: bool) -> bool:
    if not isInTerritory(candidate):
        return False
    if not isInRequestedLocations(candidate, locations):
        return False
    if candidate["years_experience"] < min_years or candidate["years_experience"] > max_years:
        return False
    if candidate["longest_gap_months"] > max_gap_months:
        return False
    if candidate["average_tenure_months"] < min_average_tenure_months:
        return False
    if require_energy and not candidate["energy_evidence"]:
        return False
    return True


def pickAcrossStates(candidates: list[dict]) -> list[dict]:
    """
    Picks candidates one state at a time, so a search over several states doesn't
    return five people from the same one. The list comes in energy-first order, so
    each state still gives up its best candidate first.
    """
    candidatesByState = {}
    for candidate in candidates:
        candidatesByState.setdefault(candidate["state"], []).append(candidate)
    pickedCandidates = []
    while len(pickedCandidates) < candidatesToReturn and any(candidatesByState.values()):
        for stateCandidates in candidatesByState.values():
            if stateCandidates and len(pickedCandidates) < candidatesToReturn:
                pickedCandidates.append(stateCandidates.pop(0))
    pickedCandidates.sort(key=lambda candidate: len(candidate["energy_evidence"]), reverse=True)
    return pickedCandidates


def pickExperienceIds(min_years: int, max_years: int) -> list[str]:
    experienceIds = []
    for bucketId, (low, high) in experienceBuckets.items():
        if low <= max_years and high >= min_years:
            experienceIds.append(bucketId)
    return experienceIds


def buildMemo23Inputs(job_titles: list[str], locations: list[str] | None, min_years: int, max_years: int, small_mid_companies_only: bool, profilesScanned: int) -> list[dict]:
    """
    memo23 takes one title and one location per run, so every job title is
    searched in every location. Public mode needs no LinkedIn cookie.
    """
    baseInput = {
        "mode": "public",
        "profileScraperMode": "Full",
        "yearsOfExperienceIds": pickExperienceIds(min_years, max_years),
        "maxResults": profilesScanned
    }
    if small_mid_companies_only:
        baseInput["companyHeadcount"] = smallMidHeadcounts
    searchInputs = []
    for jobTitle in job_titles:
        for location in locations or territoryStates:
            searchInputs.append({**baseInput, "title": jobTitle, "location": location})
    return searchInputs


def buildMaestroInputs(job_titles: list[str], locations: list[str] | None, profilesScanned: int) -> list[dict]:
    # Maestro has no experience or company size filters, those are checked after the search
    searchInputs = []
    for jobTitle in job_titles:
        for location in locations or territoryStates:
            searchInputs.append({"current_job_title": jobTitle, "location": location, "max_profiles": profilesScanned, "include_email": False})
    return searchInputs


def normalizeProfileUrl(url: str | None) -> str:
    # memo23 gives www.linkedin.com and Maestro gives linkedin.com, so the same person matches across both
    url = (url or "").lower().rstrip("/")
    return url.replace("://linkedin.com", "://www.linkedin.com")


def parseDatePart(dateText: str) -> dict | None:
    # "Aug 2025", "2007" or "Present" -> the date dict toMonthIndex expects
    dateText = dateText.strip()
    if not dateText:
        return None
    if dateText == "Present":
        return {"text": "Present"}
    parts = dateText.split()
    if len(parts) == 2 and parts[0][:3] in monthNumbers and parts[1].isdigit():
        return {"month": parts[0][:3], "year": int(parts[1]), "text": dateText}
    if len(parts) == 1 and parts[0].isdigit():
        return {"year": int(parts[0]), "text": dateText}
    return None


def parseJobDates(dateText: str | None, isCurrent: bool) -> tuple[dict | None, dict | None]:
    # "Aug 2025 - Present", "2007 - 2012" or "" -> (startDate, endDate)
    dateText = (dateText or "").split("·")[0]
    if " - " not in dateText:
        startDate = parseDatePart(dateText)
        endDate = {"text": "Present"} if isCurrent and startDate else None
        return startDate, endDate
    startText, endText = dateText.split(" - ", 1)
    return parseDatePart(startText), parseDatePart(endText)


def parseLocation(locationText: str | None) -> dict:
    # "Bel Air, Maryland, United States" or "Washington DC-Baltimore Area" -> HarvestAPI location dict
    locationText = locationText or ""
    parts = [part.strip() for part in locationText.split(",")]
    countryCode = None
    state = None
    if parts[-1] == "United States":
        countryCode = "US"
        if len(parts) >= 2:
            state = parts[-2]
    elif locationText.endswith(" Area"):
        # metro areas have no state; the search already ran inside the requested location
        countryCode = "US"
    return {"linkedinText": locationText, "countryCode": countryCode, "parsed": {"state": state}}


def memo23JobToHarvest(job: dict) -> dict:
    startDate, endDate = parseJobDates(job.get("date"), job.get("isCurrent", False))
    return {
        "position": job.get("title"),
        "companyName": job.get("company"),
        "description": job.get("description") or "",
        "employmentType": job.get("employmentType") or "",
        "startDate": startDate,
        "endDate": endDate
    }


def memo23ToHarvest(profile: dict) -> dict:
    """
    Turns a memo23 row into the HarvestAPI shape summarizeCandidate reads, so the
    screening code didn't have to change when the actors did.
    """
    nameParts = (profile.get("name") or "").split(" ", 1)
    return {
        "firstName": nameParts[0],
        "lastName": nameParts[1] if len(nameParts) > 1 else "",
        "headline": profile.get("summary") or profile.get("jobTitle"),
        "linkedinUrl": normalizeProfileUrl(profile.get("profileUrl")),
        "openToWork": profile.get("openToWork"),
        "location": parseLocation(profile.get("location")),
        "experience": [memo23JobToHarvest(job) for job in profile.get("experience") or []]
    }


def maestroJobToHarvest(job: dict) -> dict:
    # Maestro dates already look like {"year": 2025, "month": "Feb"}, a current job just has no end_date
    endDate = job.get("end_date")
    if not endDate and job.get("is_current") and job.get("start_date"):
        endDate = {"text": "Present"}
    return {
        "position": (job.get("title") or "").strip(),
        "companyName": job.get("company"),
        "description": job.get("description") or "",
        "employmentType": job.get("employment_type") or "",
        "startDate": job.get("start_date"),
        "endDate": endDate
    }


def maestroToHarvest(profile: dict) -> dict:
    basicInfo = profile.get("basic_info") or {}
    location = parseLocation((basicInfo.get("location") or {}).get("full"))
    return {
        "firstName": basicInfo.get("first_name") or "",
        "lastName": basicInfo.get("last_name") or "",
        "headline": basicInfo.get("headline"),
        "linkedinUrl": normalizeProfileUrl(basicInfo.get("profile_url")),
        "openToWork": basicInfo.get("open_to_work"),
        "location": location,
        "experience": [maestroJobToHarvest(job) for job in profile.get("experience") or []]
    }


async def runActor(client: ApifyClientAsync, runLimit: asyncio.Semaphore, actorName: str, run_input: dict) -> list[dict]:
    async with runLimit:
        run = await client.actor(actorName).call(run_input=run_input)
    rows = []
    async for row in client.dataset(run["defaultDatasetId"]).iterate_items():
        rows.append(row)
    return rows


async def runMemo23Search(client: ApifyClientAsync, runLimit: asyncio.Semaphore, run_input: dict) -> list[dict]:
    rows = await runActor(client, runLimit, memo23Actor, run_input)
    # partial rows only have name, headline and URL, so there is no work history to screen
    return [memo23ToHarvest(row) for row in rows if not row.get("partial")]


async def runMaestroSearch(client: ApifyClientAsync, runLimit: asyncio.Semaphore, run_input: dict) -> list[dict]:
    rows = await runActor(client, runLimit, maestroActor, run_input)
    return [maestroToHarvest(row) for row in rows if row.get("basic_info")]


@mcp.tool(description=findSalesCandidates_description, tags={"recruiting"})
async def findSalesCandidates(job_titles: list[str], locations: list[str] | None = None, min_years: int = 0, max_years: int = 40, require_energy: bool = False, small_mid_companies_only: bool = True, max_gap_months: int = 6, min_average_tenure_months: int = 12, exclude_names: list[str] | None = None) -> list[dict]:
    if min_years > max_years:
        return [{"error": f"min_years ({min_years}) is bigger than max_years ({max_years})"}]
    searchRuns = len(job_titles) * len(locations or territoryStates)
    if searchRuns > maxSearchRuns:
        return [{"error": f"{searchRuns} searches requested (job titles x locations), the limit is {maxSearchRuns}. Use fewer titles or name specific states."}]
    try:
        excludedNames = {normalizeName(name) for name in exclude_names or []}
        # the actors return the same top profiles each run, so scan deeper as the seen list grows
        profilesScanned = min(profilesPerSearch + len(excludedNames), maxProfilesPerSearch)
        client = ApifyClientAsync(token=apifyKey)
        runLimit = asyncio.Semaphore(maxConcurrentRuns)
        searches = []
        for run_input in buildMemo23Inputs(job_titles, locations, min_years, max_years, small_mid_companies_only, profilesScanned):
            searches.append(runMemo23Search(client, runLimit, run_input))
        for run_input in buildMaestroInputs(job_titles, locations, profilesScanned):
            searches.append(runMaestroSearch(client, runLimit, run_input))
        # one actor failing shouldn't sink the search, the other actor's results are still used
        searchOutcomes = await asyncio.gather(*searches, return_exceptions=True)
        searchResults = []
        for outcome in searchOutcomes:
            if isinstance(outcome, Exception):
                print(f"actor run failed: {outcome}", file=sys.stderr)
                continue
            searchResults.append(outcome)
        if not searchResults:
            return [{"error": f"Every actor run failed, last error: {searchOutcomes[-1]}"}]
        candidates = []
        seenUrls = set()
        for profiles in searchResults:
            for profile in profiles:
                candidate = summarizeCandidate(profile)
                if candidate["linkedin_url"] in seenUrls:
                    continue
                seenUrls.add(candidate["linkedin_url"])
                if normalizeName(candidate["name"]) in excludedNames:
                    continue
                if not isGoodCandidate(candidate, locations, max_gap_months, min_average_tenure_months, min_years, max_years, require_energy):
                    continue
                candidates.append(candidate)
        candidates.sort(key=lambda candidate: len(candidate["energy_evidence"]), reverse=True)
        return pickAcrossStates(candidates)
    except Exception as e:
        return [{"error": f"Error occurred: {e}"}]


if __name__ == "__main__":
    print(asyncio.run(megaSearch("Sunlight Energy Group solar")))