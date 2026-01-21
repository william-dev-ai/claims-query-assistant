import streamlit as st
import psycopg2
import pandas as pd
from huggingface_hub import InferenceClient

# --- CONFIGURATIE ---
st.set_page_config(page_title="Claims Query Assistant", page_icon="🔍", layout="wide")

# Credentials via Streamlit secrets
SUPABASE_HOST = st.secrets["SUPABASE_HOST"]
SUPABASE_DATABASE = st.secrets["SUPABASE_DATABASE"]
SUPABASE_USER = st.secrets["SUPABASE_USER"]
SUPABASE_PASSWORD = st.secrets["SUPABASE_PASSWORD"]
SUPABASE_PORT = st.secrets["SUPABASE_PORT"]
HF_API_KEY = st.secrets["HF_API_KEY"]

# --- FUNCTIES ---
def genereer_sql(vraag):
    """Genereer SQL query uit Nederlandse vraag via Hugging Face"""
    client = InferenceClient(token=HF_API_KEY)
    
    messages = [
        {
            "role": "user",
            "content": f"""Je bent een SQL expert. Converteer deze Nederlandse vraag naar een PostgreSQL query.

Database schema:
- Tabel: claims (claimid, polisid, schadebedrag, datumschade, typeschade)
  * typeschade: 'Auto', 'Woning', 'Reis'
  
- Tabel: polis (polisid, verzekerdeid, polisnummer, typepolis, startdatum, einddatum)
  * typepolis: 'Auto', 'Woning', 'Reis'
  * polisnummer formaat: 'PN1001', 'PN1002', etc.
  
- Tabel: verzekerde (verzekerdeid, naam, geboortedatum, geslacht, adres, postcode, woonplaats)
  * geslacht: 'M', 'V'
  * naam voorbeelden: 'Jan de Vries', 'Eva Jansen'

BELANGRIJK: Gebruik exacte waarden zoals 'Auto' (met hoofdletter), niet 'auto'.

Vraag: {vraag}

Geef alleen de SQL query terug, zonder uitleg of extra tekst."""
        }
    ]
    
    response = client.chat_completion(
        messages=messages,
        model="Qwen/Qwen2.5-Coder-32B-Instruct",
        max_tokens=200
    )
    
    sql_query = response.choices[0].message.content
    sql_query = sql_query.replace("```sql", "").replace("```", "").strip()
    
    return sql_query

def voer_query_uit(sql_query):
    """Voer SQL query uit op Supabase database"""
    conn = psycopg2.connect(
        host=SUPABASE_HOST,
        database=SUPABASE_DATABASE,
        user=SUPABASE_USER,
        password=SUPABASE_PASSWORD,
        port=SUPABASE_PORT
    )
    
    df = pd.read_sql_query(sql_query, conn)
    conn.close()
    
    return df

# --- STREAMLIT UI ---
st.title("🔍 Claims Query Assistant")
st.markdown("Stel een vraag in het Nederlands over je claims data")

# Input veld
vraag = st.text_input("Jouw vraag:", placeholder="Bijv: Hoeveel claims zijn er in totaal?")

# Zoek knop
if st.button("🔎 Zoeken", type="primary"):
    if vraag:
        with st.spinner("Bezig met genereren van SQL..."):
            try:
                # Stap 1: Genereer SQL
                sql_query = genereer_sql(vraag)
                
                st.subheader("📝 Gegenereerde SQL Query")
                st.code(sql_query, language="sql")
                
                # Stap 2: Voer query uit
                with st.spinner("Query uitvoeren..."):
                    df = voer_query_uit(sql_query)
                
                # Stap 3: Toon resultaat
                st.subheader("📊 Resultaat")
                st.dataframe(df, use_container_width=True)
                
                # Extra: Toon aantal rijen
                st.info(f"Aantal resultaten: {len(df)}")
                
            except Exception as e:
                st.error(f"Er ging iets mis: {e}")
    else:
        st.warning("Vul eerst een vraag in!")

# Sidebar met info
with st.sidebar:
    st.header("ℹ️ Over deze app")
    st.markdown("""
    Deze POC demonstreert:
    - **Frontend:** Streamlit
    - **LLM:** Hugging Face API
    - **Database:** Supabase PostgreSQL
    
    **Voorbeeldvragen:**
    - Hoeveel claims zijn er?
    - Wat is het totale schadebedrag?
    - Toon de 5 hoogste claims
    - Welke verzekerden uit Amsterdam hebben auto claims?
    - Wie zijn de 3 verzekerden met de hoogste schadebedragen?
    """)