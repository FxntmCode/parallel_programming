#include <iostream>
#include <vector>
#include <stdexcept>
#include <fstream>
#include <chrono>
#include <Eigen/Dense>
#include <omp.h>

class Matrix
{
private:
    size_t size_;
    std::vector<double> data_;

public:
    Matrix(size_t rowscols) : size_(rowscols), data_(rowscols * rowscols, 0.0) {}

    // Функция для записи элементов в матрицу
    double &operator()(size_t row, size_t col)
    {
        if (row >= size_ or col >= size_)
        {
            throw std::out_of_range("Индекс вне диапазона");
        }
        return data_[row * size_ + col];
    }

    // Тоже самое, только для чтения
    double operator()(size_t row, size_t col) const
    {
        if (row >= size_ or col >= size_)
        {
            throw std::out_of_range("Индекс вне диапазона");
        }
        return data_[row * size_ + col];
    }

    size_t get_size() const { return size_; }

    void print() const
    {
        for (size_t i = 0; i < size_; ++i)
        {
            for (size_t j = 0; j < size_; ++j)
            {
                std::cout << (*this)(i, j) << "\t";
            }
            std::cout << std::endl;
        }
    }
};

Matrix multiply_matrix(const Matrix &A, const Matrix &B)
{
    size_t N = A.get_size();
    if (N == 0 || A.get_size() != B.get_size())
    {
        throw std::invalid_argument("Ошибка: Матрицы должны быть одного размера!");
    }

    Matrix C(N);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i)
    {
        for (int k = 0; k < N; ++k)
        {
            double a_ik = A(i, k);
            for (size_t j = 0; j < N; ++j)
            {
                C(i, j) += a_ik * B(k, j);
            }
        }
    }
    return C;
}

Matrix read_matrix_from_stream(std::ifstream &file)
{
    size_t N;
    file >> N;

    Matrix matrix(N);

    for (size_t i = 0; i < N; ++i)
    {
        for (size_t j = 0; j < N; ++j)
        {
            file >> matrix(i, j);
        }
    }

    return matrix;
}

void write_matrix_to_file(const std::string &filename, const Matrix &matrix, long long duration)
{

    std::ofstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error("Не удалось открыть файл для записи: " + filename);
    }

    size_t N = matrix.get_size();

    file << N << "\n";

    for (size_t i = 0; i < N; ++i)
    {
        for (size_t j = 0; j < N; ++j)
        {
            file << matrix(i, j) << "\t";
        }
        file << "\n";
    }
    file << "Время работы программы: " << duration << " мкс";
}

Eigen::MatrixXd create_eigen_matrix(const Matrix &m)
{
    // Использует Eigen для проверки матриц на правильность умножения
    size_t N = m.get_size();
    Eigen::MatrixXd result(N, N);
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            result(i, j) = m(i, j);
        }
    }
    return result;
}

bool verify_result(const Matrix &my_matrix, const Eigen::MatrixXd &eigen_matrix)
{
    /*
    Проверяет результаты вычислений с использованием Eigen:
        Возвращает true если вычисления верны
    */
    Eigen::MatrixXd matrix_to_eigen = create_eigen_matrix(my_matrix);

    double diff = (eigen_matrix - matrix_to_eigen).norm();
    if (diff < 1e-9)
    {
        return true;
    }
    else
    {
        return false;
    }
}

int main()
{
    std::ifstream file("matrix.txt");
    if (!file.is_open())
    {
        throw std::runtime_error("Не удалось открыть файл");
    }

    Matrix A = read_matrix_from_stream(file);
    Matrix B = read_matrix_from_stream(file);

    Eigen::MatrixXd M = create_eigen_matrix(A);
    Eigen::MatrixXd K = create_eigen_matrix(B);
    Eigen::MatrixXd F = M * K;

    std::cout << "Потоков: " << omp_get_max_threads() << std::endl;
    std::cout << "Ядер: " << omp_get_num_procs() << std::endl;
#pragma omp parallel
    {
#pragma omp master
        std::cout << "Работает потоков: " << omp_get_num_threads() << std::endl;
    }

    auto start = std::chrono::steady_clock::now();
    Matrix C = multiply_matrix(A, B);
    auto end = std::chrono::steady_clock::now();

    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        if (verify_result(C, F))
    {
        std::cout << "Проверки выполнены успешно!\n";
    }
    else
    {
        std::cout << "Не удалось пройти проверку на умножение!\n";
    }

    std::cout << "Time: " << duration.count() << " mcs\n";
    write_matrix_to_file("result.txt", C, duration.count());

    return 0;
}
