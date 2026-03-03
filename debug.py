from nlp_pipeline import simplify_with_transformer, analyze_text
from simplifier import simplify_text

text = "The ramifications of this convoluted explanation were incomprehensible to the majority of the audience"
print("ORIGINAL:", text)

# 1. Test transformer raw
out_transformer = simplify_text(text, passes=2)
print("TRANSFORMER:", out_transformer)

# 2. Test analysis
diff, sugg = analyze_text(out_transformer)
print("DIFFICULT WORDS:", diff)
print("SUGGESTIONS:", sugg)

# 3. Test hybrid
out_hybrid = simplify_with_transformer(text, passes=2, hybrid=True)
print("HYBRID:", out_hybrid)
