# GNN Airbnb

Predicting Airbnb listing prices with graph neural networks: each listing is a node, edges join nearby listings, and a GCN (graph convolutional network) and a GAE (graph autoencoder) learn from the neighbourhood as well as the listing itself.

**Status: work in progress.** Data analysis, feature selection and graph construction are done; the GCN and GAE models are not trained yet.

![Listings graph](public/image.png)

## What is in the notebook

`gcn_price_prediction.ipynb`:

1. **Data analysis** of an [Inside Airbnb](https://insideairbnb.com/get-the-data/) `listings.csv`.
2. **Price map**: a KNN graph of listings over a Folium map, coloured by price (`knn_graph_map_temperature.html`).
3. **Feature selection**: price-derived features (`price_per_*`, correlation 0.89–0.96 with price) are dropped to avoid leakage; 11 independent node features remain (accommodates, bedrooms, amenities, reviews, neighbourhood price statistics, ...).
4. **Graph**: a symmetric KNN adjacency (13,162 listings, 318,294 non-zero entries), checked for spatial autocorrelation with Moran's I, then turned into a PyTorch Geometric `Data` object.
5. **Models** (next): GCN for price regression, GAE for listing embeddings.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12+.

```sh
uv sync
mkdir -p data   # put Inside Airbnb's listings.csv here (data/ is git-ignored)
uv run jupyter lab
```

Stack: PyTorch, PyTorch Geometric, PyTorch Lightning, scikit-learn, libpysal/esda, Folium, NetworkX.
