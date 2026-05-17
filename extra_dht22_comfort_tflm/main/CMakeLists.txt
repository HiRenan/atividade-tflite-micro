idf_component_register(
    SRCS "main.cc" "model_data.cc"
    INCLUDE_DIRS "."
    PRIV_REQUIRES spi_flash dht
)
