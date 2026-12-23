from django.urls import path
from . import views
urlpatterns = [
 path('', views.dashboard, name='dashboard'),
 path('sample-csv/', views.download_sample, name='download_sample'),
]
