output "container_app_url" {
  description = "Public HTTPS URL for the FastAPI service."
  value       = "https://${azurerm_container_app.api.ingress[0].fqdn}"
}

output "resource_group" {
  value = azurerm_resource_group.rg.name
}