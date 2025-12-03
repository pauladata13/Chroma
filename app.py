import gradio as gr
import chromadb
import uuid
import json
from sentence_transformers import SentenceTransformer



client = chromadb.EphemeralClient()



model = SentenceTransformer("distiluse-base-multilingual-cased-v2")



try:
    client.delete_collection("documents")
except:
    pass

collection = client.get_or_create_collection(name="documents")



def subir_ficheros(files):
    if not files:
        return "Non hai ficheiros."

    contador = 0

    for f in files:
        try:
            filepath = f.name
            filename = str(f)

            with open(filepath, "r", encoding="utf-8") as infile:
                data = json.load(infile)

            texto = json.dumps(data, ensure_ascii=False)

            embedding = model.encode(texto).tolist()

            collection.add(
                documents=[texto],
                embeddings=[embedding],
                metadatas=[{"filename": filename}],
                ids=[str(uuid.uuid4())]
            )

            contador += 1

        except Exception as e:
            print(f"Erro lendo {f}: {e}")
            continue

    print("\n===== DOCUMENTOS DESPOIS DE SUBIR =====")
    print(collection.get(include=["documents", "metadatas"]))
    print("========================================\n")

    return f"{contador} documentos subidos."



def consulta_semantica(query):
    if collection.count() == 0:
        return "A colección está baleira. Suba documentos primeiro."


    query_emb = model.encode(query).tolist()


    resultado = collection.query(
        query_embeddings=[query_emb],
        n_results=1
    )

    documento = resultado["documents"][0][0]
    filename = resultado["metadatas"][0][0]["filename"]

    return f"Documento máis relevante: {filename}\n\n{documento[:1500]}..."



with gr.Blocks() as demo:

    with gr.Tab("Subida de ficheiros"):
        gr.Markdown("### Sube ficheiros JSON con texto")
        uploader = gr.File(file_types=[".json"], file_count="multiple")
        btn_subir = gr.Button("Subir documentos")
        status = gr.Textbox(interactive=False)
        btn_subir.click(subir_ficheros, uploader, status)

    with gr.Tab("Consulta"):
        gr.Markdown("### Introduce unha pregunta e verás o documento máis relevante")
        text_query = gr.Textbox(placeholder="Escribe a túa pregunta aquí...")
        btn_buscar = gr.Button("Buscar")
        output = gr.Textbox(lines=12)
        btn_buscar.click(consulta_semantica, text_query, output)

demo.launch()
