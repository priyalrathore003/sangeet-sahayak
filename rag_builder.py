"""
rag_builder.py
Builds ChromaDB knowledge base with Indian classical music content.
Seeds ragas, taals, practice techniques, and gharana knowledge.
Run once: python rag_builder.py
"""

import chromadb
import os
from chromadb.utils import embedding_functions

CHROMA_PATH = "/tmp/sangeet_db"

KNOWLEDGE = [
    # ── Ragas ──────────────────────────────────────────────────────────────
    {
        "id": "raga_yaman",
        "content": """राग यमन: यह कल्याण थाट का राग है। 
        आरोह: ना रे ग म॑ प ध नि सा। 
        अवरोह: सा नि ध प म॑ ग रे सा।
        विशेषता: तीव्र मध्यम (म॑) इस राग की पहचान है।
        गाने का समय: रात का पहला प्रहर (संध्याकाल)।
        भाव: शांत, भक्तिपूर्ण, प्रेमपूर्ण।
        प्रसिद्ध रचनाएं: 'एक तारा बोले', 'कल कल करती'।
        अभ्यास युक्ति: पहले सा रे ग म॑ को धीरे-धीरे गाएं।
        तीव्र मध्यम को स्पष्ट करना जरूरी है।""",
        "metadata": {"type": "raga", "thaat": "kalyan", "time": "evening"}
    },
    {
        "id": "raga_bhairav",
        "content": """राग भैरव: भैरव थाट का मुख्य राग।
        आरोह: सा रे॒ ग म प ध॒ नि सा।
        अवरोह: सा नि ध॒ प म ग रे॒ सा।
        विशेषता: कोमल रे और कोमल ध इस राग की पहचान है।
        गाने का समय: प्रातःकाल (सुबह)।
        भाव: गंभीर, भक्तिपूर्ण, शांत।
        अभ्यास युक्ति: कोमल रे पर विशेष ध्यान दें।
        सुबह जल्दी अभ्यास करने से यह राग जल्दी याद होता है।""",
        "metadata": {"type": "raga", "thaat": "bhairav", "time": "morning"}
    },
    {
        "id": "raga_bhairavi",
        "content": """राग भैरवी: यह भैरवी थाट का राग है।
        आरोह: सा रे॒ ग॒ म प ध॒ नि॒ सा।
        अवरोह: सा नि॒ ध॒ प म ग॒ रे॒ सा।
        विशेषता: सभी कोमल स्वर। विदाई का राग माना जाता है।
        गाने का समय: सुबह, लेकिन किसी भी कार्यक्रम के अंत में।
        भाव: करुण, विदाई, शांत।
        प्रसिद्ध रचनाएं: 'बाबुल मोरा', 'जमुना के तट'।
        अभ्यास युक्ति: सभी कोमल स्वरों को धीरे-धीरे साधें।""",
        "metadata": {"type": "raga", "thaat": "bhairavi", "time": "morning"}
    },
    {
        "id": "raga_desh",
        "content": """राग देश: खमाज थाट का राग।
        आरोह: सा रे म प नि सा।
        अवरोह: सा नि ध प म ग रे सा।
        विशेषता: गा और नि दोनों रूपों में आते हैं।
        गाने का समय: रात का दूसरा प्रहर।
        भाव: श्रृंगार, प्रेम, हल्का-फुल्का।
        प्रसिद्ध रचनाएं: 'वंदे मातरम्', 'सारे जहां से अच्छा'।
        अभ्यास युक्ति: ग और नि के दोनों रूपों का अभ्यास करें।""",
        "metadata": {"type": "raga", "thaat": "khamaj", "time": "night"}
    },
    {
        "id": "raga_todi",
        "content": """राग तोड़ी: तोड़ी थाट का प्रमुख राग।
        आरोह: सा रे॒ ग॒ म॑ प ध॒ नि सा।
        अवरोह: सा नि ध॒ प म॑ ग॒ रे॒ सा।
        विशेषता: कोमल रे, कोमल ग, तीव्र म, कोमल ध।
        गाने का समय: दोपहर पूर्व।
        भाव: करुण, विरह, गहरा।
        अभ्यास युक्ति: बहुत कठिन राग है। पहले आरोह-अवरोह धीरे-धीरे साधें।
        तीव्र मध्यम पर ध्यान दें।""",
        "metadata": {"type": "raga", "thaat": "todi", "time": "late_morning"}
    },

    # ── Taals ──────────────────────────────────────────────────────────────
    {
        "id": "taal_teental",
        "content": """तीनताल: सबसे प्रचलित ताल।
        मात्राएं: 16 मात्राएं।
        विभाग: 4+4+4+4 (चार विभाग)।
        ठेका: धा धिन् धिन् धा | धा धिन् धिन् धा | धा तिन् तिन् ता | ता धिन् धिन् धा।
        खाली: 9वीं मात्रा पर खाली।
        उपयोग: बड़ा ख्याल, छोटा ख्याल, ठुमरी।
        अभ्यास: पहले बोल बोलें, फिर ताली दें।
        शुरुआत के लिए सबसे अच्छी ताल।""",
        "metadata": {"type": "taal", "matras": 16}
    },
    {
        "id": "taal_ektaal",
        "content": """एकताल: 12 मात्राओं की ताल।
        मात्राएं: 12।
        विभाग: 2+2+2+2+2+2 (छह विभाग)।
        ठेका: धिन् धिन् | धागे तिरकिट | तू ना | कत् ता | धागे तिरकिट | धिन् ना।
        उपयोग: बड़ा ख्याल, विलंबित।
        अभ्यास: तिरकिट को स्पष्ट करना जरूरी है।""",
        "metadata": {"type": "taal", "matras": 12}
    },
    {
        "id": "taal_rupak",
        "content": """रूपक ताल: 7 मात्राओं की ताल।
        मात्राएं: 7।
        विभाग: 3+2+2।
        ठेका: तीन् तीन् ना | धी ना | धी ना।
        विशेषता: पहली मात्रा पर खाली (अनोखी बात)।
        उपयोग: भजन, ठुमरी।""",
        "metadata": {"type": "taal", "matras": 7}
    },

    # ── Practice techniques ────────────────────────────────────────────────
    {
        "id": "practice_riyaz",
        "content": """रियाज़ कैसे करें - सही तरीका:
        1. हमेशा सुबह रियाज़ करें - आवाज़ सबसे अच्छी होती है।
        2. पहले सरगम से शुरू करें: सा रे ग म प ध नि सा।
        3. तानपुरा या श्रुति बॉक्स के साथ अभ्यास करें।
        4. धीमी गति से शुरू करें, जल्दबाजी न करें।
        5. कम से कम 1 घंटे का रियाज़ करें।
        6. आलाप पहले, फिर बंदिश।
        7. गले को कभी जबरदस्ती न करें।
        8. पानी पीते रहें।
        9. एक राग को पूरी तरह साधें, फिर दूसरे पर जाएं।
        10. गुरु का मार्गदर्शन सबसे जरूरी है।""",
        "metadata": {"type": "practice", "category": "general"}
    },
    {
        "id": "practice_sur_sadhana",
        "content": """सुर साधना - स्वर को शुद्ध करना:
        शुद्ध सुर के लिए:
        1. तानपुरा के साथ 'आ' का अभ्यास करें।
        2. हर स्वर को कम से कम 30 सेकंड तक साधें।
        3. श्वास नियंत्रण पर ध्यान दें।
        4. नाक से नहीं, डायाफ्राम से गाएं।
        5. कोमल स्वरों (रे॒ ग॒ ध॒ नि॒) का खास अभ्यास करें।
        6. मींड और गमक को धीरे-धीरे साधें।
        बेसुरेपन का कारण अक्सर सुनने की कमी होती है।
        ज्यादा सुनें, ज्यादा सीखें।""",
        "metadata": {"type": "practice", "category": "sur"}
    },
    {
        "id": "practice_beginners",
        "content": """नए सीखने वालों के लिए मार्गदर्शन:
        शुरुआत कहाँ से करें:
        1. पहले सात स्वर सीखें: सा रे ग म प ध नि।
        2. फिर सरल राग जैसे यमन या भूपाली से शुरू करें।
        3. तीनताल सीखें - सबसे आसान ताल।
        4. हर दिन थोड़ा-थोड़ा करें।
        5. किसी अच्छे गुरु से सीखें।
        6. रेकॉर्ड करके सुनें - खुद की गलतियां पकड़ें।
        7. जल्दबाजी न करें - संगीत साधना है।
        याद रखें: कुछ भी रातोंरात नहीं होता। धैर्य रखें।""",
        "metadata": {"type": "practice", "category": "beginners"}
    },
    {
        "id": "gharana_knowledge",
        "content": """घराने और उनकी विशेषताएं:
        ग्वालियर घराना: सबसे पुराना। स्पष्टता और शुद्धता पर जोर।
        किराना घराना: भावपूर्ण गायन। सुर साधना पर जोर।
        जयपुर-अतरौली: लय और ताल पर जोर। तान पर विशेष ध्यान।
        आगरा घराना: खुला गला, जोरदार आवाज़।
        पटियाला घराना: ठुमरी और सौंदर्य पर जोर।
        प्रत्येक घराने की अपनी खासियत होती है।
        शुरुआत में जो गुरु मिले उनका घराना सीखें।""",
        "metadata": {"type": "gharana", "category": "general"}
    },
    {
        "id": "voice_care",
        "content": """आवाज़ की देखभाल - गायकों के लिए:
        क्या करें:
        1. गुनगुना पानी पिएं।
        2. शहद और अदरक का काढ़ा लें।
        3. पर्याप्त नींद लें।
        4. नाक से सांस लें, मुंह से नहीं।
        क्या न करें:
        1. ठंडा पानी न पिएं गाने से पहले।
        2. चिल्लाएं नहीं।
        3. बहुत ज्यादा मसालेदार खाना न खाएं।
        4. धूम्रपान बिल्कुल नहीं।
        5. AC में ज्यादा न रहें।
        आवाज़ टूटे तो आराम करें। जबरदस्ती न गाएं।
        गला खराब हो तो नमक पानी से गरारे करें।""",
        "metadata": {"type": "voice_care", "category": "health"}
    },
]


def build_knowledge_base():
    """Seed ChromaDB with Indian classical music knowledge."""
    print("Building Sangeet Sahayak knowledge base...")

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Drop existing collection if rebuilding
    try:
        client.delete_collection("sangeet")
    except Exception:
        pass

    collection = client.create_collection(
        name="sangeet",
        embedding_function=ef,
        metadata={"description": "Indian classical music knowledge"}
    )

    ids       = [item["id"]       for item in KNOWLEDGE]
    documents = [item["content"]  for item in KNOWLEDGE]
    metadatas = [item["metadata"] for item in KNOWLEDGE]

    collection.add(ids=ids, documents=documents, metadatas=metadatas)
    print(f"✓ Seeded {len(KNOWLEDGE)} documents into knowledge base")
    return collection


def get_collection():
    """Get existing collection."""
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name="sangeet",
        embedding_function=ef,
    )


def retrieve(query: str, n: int = 3) -> str:
    """Retrieve relevant knowledge for a query."""
    collection = get_collection()
    results = collection.query(
        query_texts=[query],
        n_results=n,
    )
    docs = results["documents"][0]
    return "\n\n".join(docs)


if __name__ == "__main__":
    build_knowledge_base()
    print("Knowledge base ready.")
    test = retrieve("यमन राग कैसे गाएं")
    print(f"\nTest query result:\n{test[:200]}")
