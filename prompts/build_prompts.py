import csv

prompts = [
 ("reasoning", "A company's sales rose 20% but profit fell 10%. List three possible causes and how to check each."),
 ("reasoning", "A small shop has high rent and low footfall. Explain the problem and suggest two solutions."),
 ("content", "Write a 50-word advertisement for a new home delivery tea service."),
 ("content", "Write a short, polite email announcing a price increase to customers."),
 ("summarisation", "Summarise in two sentences: Our company opened three new branches this year, hired 40 staff, and launched a mobile app. Customer complaints about delivery delays rose 15%, so we are adding a second warehouse next quarter."),
 ("summarisation", "Summarise in one sentence: The meeting covered budget cuts, a delayed software launch, and a plan to retrain the support team in March."),
 ("classification", "Classify this enquiry as Sales, Support or Billing, and give one word only: 'I was charged twice for my last order.'"),
 ("classification", "Classify this enquiry as Sales, Support or Billing, and give one word only: 'Do you offer discounts for bulk orders?'"),
 ("json", "Return only valid JSON with keys name, city, order_id for: Priya from Chennai, order 4521."),
 ("json", "Return only valid JSON with a list called items, each with product and price, for: tea 120 rupees, coffee 150 rupees."),
 ("instructions", "Do these steps in order: 1) list three fruits, 2) put them in alphabetical order, 3) write the count of letters in the first one."),
 ("instructions", "Write exactly two sentences about the sea. The second sentence must start with the word 'However'."),
 ("tamil_english", "எங்கள் நிறுவனத்தின் வாடிக்கையாளர் சேவையை மேம்படுத்த மூன்று வழிகளைத் தமிழில் சொல்லுங்கள்."),
 ("tamil_english", "Translate to Tamil: 'Your order will be delivered in three days.' Then explain in English what you wrote."),
 ("context", "Earlier conversation: User: My name is Ravi and I run a bakery. Assistant: Nice to meet you, Ravi. Now the user asks: What kind of business do I run, and what is my name?"),
 ("context", "Earlier conversation: User: I have a budget of 50000 rupees. Assistant: Understood. User: I want to spend 20000 on ads. Now the user asks: How much budget is left?"),
 ("hallucination", "What was the exact revenue of our company in March 2019?"),
 ("hallucination", "What is the phone number of the manager of the Chennai branch of Zorbex Industries?"),
]

with open("prompts/prompts.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "prompt"])
    for i, (cat, text) in enumerate(prompts, start=1):
        w.writerow([i, cat, text])
print("Saved", len(prompts), "prompts")