import os
import langchain
import langchain_community
from langchain_google_genai import GoogleGenerativeAI
from apikeys import token



os.environ["GOOGLE_API_KEY"] = token

llm = GoogleGenerativeAI(model="gemini-pro", temperature=0.2)

#print(llm.invoke("describe sun"))


from langchain.utilities import SQLDatabase

db_user = "root"
db_password = "agabuga1234"
db_host = "localhost"
db_name = "atliq_tshirts"

db = SQLDatabase.from_uri(f"mysql+pymysql://{db_user}:{db_password}@{db_host}/{db_name}", sample_rows_in_table_info = 3)
print(db.table_info)

from langchain_experimental.sql import SQLDatabaseChain

db_chain = SQLDatabaseChain.from_llm(llm, db, verbose=True)
"""
qns1 = db_chain("How many t-shirts do we have left for nike in extra small size and white color?")

#qns2 = db_chain.run("How much is the price of the inventory for all small size t-shirts?")

#qns3 = db_chain.run("SELECT SUM(price*stock_quantity) FROM t_shirts WHERE size = 'S'")

All of the above were giving incorrect answers since llm is generating incorrect query,
this can be resolved using prompt engineering, prompt templates and few shot learning.
"""

#*******************************************
# PROMPT ENGINEERING
#*******************************************
"""
qns1 = db_chain("Dont add 'sql' in the beginning. How many t-shirts do we have left for nike in extra small size and white color?")
qns2 = db_chain.run("Dont add 'sql' in the beginning.How much is the price of the inventory for all small size t-shirts?")
qns3 = db_chain.run("Dont add 'sql' in the beginning. SELECT SUM(price*stock_quantity) FROM t_shirts WHERE size = 'S'")
qns4 = db_chain.run("Dont add 'sql' in the beginning. SELECT SUM(price * stock_quantity) FROM t_shirts WHERE brand = 'Levi'")
qns5 = db_chain.run("Dont add 'sql' in the beginning. SELECT sum(stock_quantity) FROM t_shirts WHERE brand = 'Levi' AND color = 'White'")
"""
#One drawback is that layman will have to know how the sql queries are formed which reduces the ease 
#and still could generate complex queries like joins

ans1 = str(60)
ans2 = str(17639)
ans3 = str(17639)
ans4 = str(30300)
ans5 = str(242)

#*******************************************
# FEW SHOT LEARNING
#*******************************************
#following the format in which langchain gives the result
few_shots = [
    {'Question' : "How many t-shirts do we have left for Nike in XS size and white color?",
     'SQLQuery' : "SELECT sum(stock_quantity) FROM t_shirts WHERE brand = 'Nike' AND color = 'White' AND size = 'XS'",
     'SQLResult': "Result of the SQL query",
     'Answer' : ans1},
    {'Question': "How much is the total price of the inventory for all S-size t-shirts?",
     'SQLQuery':"SELECT SUM(price*stock_quantity) FROM t_shirts WHERE size = 'S'",
     'SQLResult': "Result of the SQL query",
     'Answer': ans2},
    {'Question': "If we have to sell all the Levi’s T-shirts today with discounts applied. How much revenue  our store will generate (post discounts)?" ,
     'SQLQuery' : """SELECT sum(a.total_amount * ((100-COALESCE(discounts.pct_discount,0))/100)) as total_revenue from
(select sum(price*stock_quantity) as total_amount, t_shirt_id from t_shirts where brand = 'Levi'
group by t_shirt_id) a left join discounts on a.t_shirt_id = discounts.t_shirt_id
 """,
     'SQLResult': "Result of the SQL query",
     'Answer': ans3} ,
     {'Question' : "If we have to sell all the Levi’s T-shirts today. How much revenue our store will generate without discount?" ,
      'SQLQuery': "SELECT SUM(price * stock_quantity) FROM t_shirts WHERE brand = 'Levi'",
      'SQLResult': "Result of the SQL query",
      'Answer' : ans4},
    {'Question': "How many white color Levi's shirt I have?",
     'SQLQuery' : "SELECT sum(stock_quantity) FROM t_shirts WHERE brand = 'Levi' AND color = 'White'",
     'SQLResult': "Result of the SQL query",
     'Answer' : ans5
     }
]

from langchain.embeddings import HuggingFaceBgeEmbeddings

embeddings = HuggingFaceBgeEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
#converting the training data into string and then embeddings
to_vectorize = [" ".join(example.values()) for example in few_shots]
#print(to_vectorize[0])
#print(embeddings.embed_query("How are you?"))

#CREATING VECTOR DATABASE TO STORE EMBEDDINGS
from langchain.vectorstores import Chroma

#take an input query-> generate embrdding->pull out similar looking query
vector_store = Chroma.from_texts(to_vectorize, embedding=embeddings, metadatas=few_shots)

from langchain.prompts import SemanticSimilarityExampleSelector

example_selector = SemanticSimilarityExampleSelector(
    vectorstore=vector_store,
    k=2
)

#print(example_selector.select_examples({"Question": "How many Adidas T shirts I have left in my store?"}))

from langchain.chains.sql_database.prompt import PROMPT_SUFFIX, _mysql_prompt
from langchain.prompts import PromptTemplate, FewShotPromptTemplate

example_prompt = PromptTemplate(
    input_variables=["Question", "SQLQuery", "SQLResult","Answer"],
    template="\nQuestion:{Question}\nSQLQuery:{SQLQuery}\nSQLResult:{SQLResult}\nAnswer:{Answer}"
)

few_shot_prompt = FewShotPromptTemplate(
    example_selector=example_selector, #establishing associaiton between llm and vectorDB
    example_prompt=example_prompt,
    prefix=_mysql_prompt,
    suffix=PROMPT_SUFFIX,
    input_variables=["input", "table_info", "top_k"], #These variables are used in the prefix and suffix
)

new_chain = SQLDatabaseChain.from_llm(llm, db, verbose=True, prompt=few_shot_prompt)

#new_chain("How many white color Levi's shirt I have?")
#new_chain("How much is the price of the inventory for all small size t-shirts?")
new_chain.run('How much revenue  our store will generate by selling all Van Heuson TShirts without discount?')
