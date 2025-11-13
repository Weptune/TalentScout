import google.generativeai as genai

genai.configure(api_key="AIzaSyDjTI1471goJa_X0BfEhcpWs5wljXq_zfE")

print("Listing available models:\n")

try:
    models = genai.list_models()
    for m in models:
        print("-", m.name)
except Exception as e:
    print("ERROR:", e)
