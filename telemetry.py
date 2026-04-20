import os

def init_telemetry():
    connection_string = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if not connection_string:
        print("WARNING: APPLICATIONINSIGHTS_CONNECTION_STRING not set - telemetry disabled")
        return
    from azure.monitor.opentelemetry import configure_azure_monitor
    configure_azure_monitor(connection_string=connection_string)
    print("Application Insights initialized.")