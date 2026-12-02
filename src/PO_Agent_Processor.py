
import requests
from math import isclose
from bc_client import get_access_token

# -----------------------------------
# CONFIGURATION
# -----------------------------------

TENANT_ID = "e4a694b4-8eec-42b1-bdef-045cc2fb98c2"
ENVIRONMENT = "Harshda"
COMPANY_NAME = "CRONUS IN"

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:latest"

BASE_URL = (
    f"https://api.businesscentral.dynamics.com/v2.0/"
    f"{TENANT_ID}/{ENVIRONMENT}"
)


# -----------------------------------
# CONNECT TO BUSINESS CENTRAL
# -----------------------------------

def connect_to_bc():

    print("Connecting to Business Central...")

    token = get_access_token()

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "Content-Type": "application/json"
    }

    companies_url = f"{BASE_URL}/api/v2.0/companies"

    response = requests.get(
        companies_url,
        headers=headers,
        timeout=60
    )

    response.raise_for_status()

    companies = response.json().get("value", [])

    company = next(
        (
            item for item in companies
            if item.get("name") == COMPANY_NAME
        ),
        None
    )

    if company is None:
        raise Exception("Business Central company not found.")

    company_id = company["id"]

    api_url = (
        f"{BASE_URL}/api/defaultPublisher/purchaseAgent/"
        f"v1.0/companies({company_id})/poAgentRequests"
    )

    print("Business Central connection successful.")

    return headers, api_url


# -----------------------------------
# GET NEW PURCHASE REQUESTS
# -----------------------------------

def get_new_requests(headers, api_url):

    response = requests.get(
        api_url,
        headers=headers,
        timeout=60
    )

    response.raise_for_status()

    records = response.json().get("value", [])

    new_requests = [
        record for record in records
        if record.get("status") == "New"
    ]

    print("New requests found:", len(new_requests))

    return new_requests


# -----------------------------------
# PARSE PURCHASE REQUEST DETAILS
# -----------------------------------

def parse_request(request_text):

    details = {}

    for part in request_text.split(";"):

        if ":" in part:

            key, value = part.split(":", 1)

            details[key.strip()] = value.strip()

    return details


# -----------------------------------
# CONVERT TEXT TO NUMBER
# -----------------------------------

def to_number(value):

    if value is None or str(value).strip() == "":
        return 0.0

    cleaned_value = str(value).strip().replace(",", "")

    return float(cleaned_value)


# -----------------------------------
# VALIDATE PURCHASE REQUEST
# -----------------------------------

def validate_purchase_request(details):

    issues = []

    # Check required text fields
    required_fields = [
        "Item No.",
        "Item Description",
        "Vendor No.",
        "Vendor Name"
    ]

    for field in required_fields:

        if not details.get(field, "").strip():
            issues.append(f"{field} is missing.")

    # Convert numeric fields
    try:

        required = to_number(
            details.get("Required Quantity")
        )

        available = to_number(
            details.get("Available Inventory")
        )

        submitted_quantity = to_number(
            details.get("Purchase Quantity")
        )

        unit_cost = to_number(
            details.get("Unit Cost")
        )

        submitted_amount = to_number(
            details.get("Estimated Amount")
        )

    except ValueError:

        return 0, 0, [
            "One or more numeric fields contain invalid values."
        ]

    # Validate input values
    if required <= 0:
        issues.append(
            "Required Quantity must be greater than zero."
        )

    if available < 0:
        issues.append(
            "Available Inventory cannot be negative."
        )

    if unit_cost < 0:
        issues.append(
            "Unit Cost cannot be negative."
        )

    # Calculate expected values
    calculated_quantity = max(
        0,
        required - available
    )

    calculated_amount = (
        calculated_quantity * unit_cost
    )

    # Check whether purchase is actually required
    if calculated_quantity <= 0:

        issues.append(
            "No purchase is required because available inventory "
            "is sufficient to meet the required quantity."
        )

    elif unit_cost <= 0:

        issues.append(
            "Unit Cost must be greater than zero."
        )

    # Compare submitted values with calculated values
    if not isclose(
        submitted_quantity,
        calculated_quantity,
        rel_tol=0,
        abs_tol=0.00001
    ):

        issues.append(
            f"Purchase Quantity mismatch. "
            f"Submitted: {submitted_quantity}, "
            f"Expected: {calculated_quantity}"
        )

    if not isclose(
        submitted_amount,
        calculated_amount,
        rel_tol=0,
        abs_tol=0.01
    ):

        issues.append(
            f"Estimated Amount mismatch. "
            f"Submitted: {submitted_amount}, "
            f"Expected: {calculated_amount}"
        )

    return calculated_quantity, calculated_amount, issues


# -----------------------------------
# SEND REQUEST TO OLLAMA
# -----------------------------------

def analyze_with_ai(details, purchase_quantity, calculated_amount):

    prompt = f"""
You are an AI Purchase Order Assistant.

Analyse the following validated purchase request.

Purchase Request: {details.get('Purchase Request No.')}
Item Number: {details.get('Item No.')}
Item Description: {details.get('Item Description')}

Required Quantity: {details.get('Required Quantity')}
Available Inventory: {details.get('Available Inventory')}

Calculated Purchase Quantity: {purchase_quantity}

Vendor Number: {details.get('Vendor No.')}
Vendor Name: {details.get('Vendor Name')}

Unit Cost: {details.get('Unit Cost')}
Calculated Estimated Amount: {calculated_amount}

Expected Receipt Date: {details.get('Expected Receipt Date')}
Reason for Purchase: {details.get('Reason for Purchase')}

PURCHASE CALCULATION RULES:

1. Purchase Quantity is calculated as:
   Required Quantity - Available Inventory.

2. If Required Quantity is greater than Available Inventory,
   additional purchasing is required.

3. If Available Inventory is equal to or greater than
   Required Quantity, no additional purchase is required.

4. Always use the Python-calculated Purchase Quantity
   provided above.

5. Never say inventory is sufficient when there is a shortage.

YOUR RESPONSIBILITIES:

1. Explain why the purchase is required using the
   provided purchase reason.
2. Review available inventory.
3. Explain the calculated purchase quantity.
4. Review the estimated purchase amount.
5. Identify purchasing risks based only on supplied information.
6. Provide a short recommendation for the manager.

IMPORTANT RULES:

- Use only the supplied information.
- Do not invent vendor details or prices.
- Do not invent reasons for purchasing.
- Do not assume stock is expired or damaged unless explicitly stated.
- Do not assume a currency symbol.
- If information is missing, clearly state that it was not provided.
- Do not change the calculated purchase quantity.
- Do not approve the purchase.
- Do not create a Purchase Order.
- The manager makes the final approval decision.

Provide a clear and concise analysis.
"""


    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=180
    )

    response.raise_for_status()

    result = response.json()

    return result.get("response", "").strip()


# -----------------------------------
# UPDATE BUSINESS CENTRAL REQUEST
# -----------------------------------

def update_bc_request(headers, api_url, record, status, analysis):

    record_id = record.get("id")

    if not record_id:
        raise Exception("Request SystemId is missing.")

    update_url = f"{api_url}({record_id})"

    payload = {
        "status": status,
        "aiAnalysisResult": analysis[:2048]
    }

    update_headers = headers.copy()
    update_headers["If-Match"] = "*"

    response = requests.patch(
        update_url,
        headers=update_headers,
        json=payload,
        timeout=60
    )

    response.raise_for_status()

    print(
        "Business Central request updated:",
        record.get("requestEntryNo"),
        "Status:",
        status
    )


# -----------------------------------
# PROCESS ONE PURCHASE REQUEST
# -----------------------------------

def process_request(headers, api_url, record):

    entry_no = record.get("requestEntryNo")

    print("\n--------------------------------")
    print("Processing Request:", entry_no)

    try:

        # Read request details
        request_text = record.get("requestText", "")

        details = parse_request(request_text)

        # Validate request before calling AI
        (
            purchase_quantity,
            calculated_amount,
            issues
        ) = validate_purchase_request(details)

        # Stop processing if validation fails
        if issues:

            validation_message = (
                "Request validation failed:\n"
                + "\n".join(issues)
            )

            update_bc_request(
                headers,
                api_url,
                record,
                "NeedsClarification",
                validation_message
            )

            print("\nRequest requires correction:")

            for issue in issues:
                print("-", issue)

            return

        print("Purchase Quantity:", purchase_quantity)
        print("Estimated Amount:", calculated_amount)

        # Update status to Processing
        update_bc_request(
            headers,
            api_url,
            record,
            "processing",
            "AI analysis is in progress."
        )

        # Send validated information to Ollama
        print("\nSending request to Ollama...")

        ai_result = analyze_with_ai(
            details,
            purchase_quantity,
            calculated_amount
        )

        if not ai_result:
            raise Exception("Ollama returned an empty response.")

        print("\nAI ANALYSIS:")
        print(ai_result)

        # Save AI result in Business Central
        update_bc_request(
            headers,
            api_url,
            record,
            "ReadyForReview",
            ai_result
        )

        print("\nRequest successfully analysed.")

    except Exception as error:

        print("\nProcessing failed:", error)

        try:

            update_bc_request(
                headers,
                api_url,
                record,
                "Failed",
                f"Processing failed: {str(error)}"
            )

        except Exception as update_error:

            print(
                "Could not update failure status:",
                update_error
            )


# -----------------------------------
# MAIN PROGRAM
# -----------------------------------

def main():

    try:

        headers, api_url = connect_to_bc()

        new_requests = get_new_requests(
            headers,
            api_url
        )

        if not new_requests:

            print("No new purchase requests found.")
            return

        # Process all New requests
        for record in new_requests:

            process_request(
                headers,
                api_url,
                record
            )

        print("\nPO AGENT PROCESSING COMPLETED.")

    except Exception as error:

        print("\nERROR:", error)


if __name__ == "__main__":
    main()
